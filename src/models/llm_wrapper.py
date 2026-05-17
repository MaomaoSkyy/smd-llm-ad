"""Qwen2.5-7B-Instruct + LoRA + soft-token 注入。

工作流程:
    1. 加载 base + apply LoRA
    2. 把 prompt_template 用 chat template 包装，得到 chatml 文本
    3. 在 "<TS>" 处切成 prefix / suffix，预 tokenize 一次缓存住
    4. forward(soft_tokens) 时:
         - 拿 base embed_tokens(prefix_ids) 得到 prefix_embeds
         - 同理 suffix_embeds
         - 拼成 (prefix_embeds, soft_tokens, suffix_embeds)
         - 整段过 LLM，取最后一层 hidden 的最后一个位置当 "[CLS]"
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import DictConfig


def _resolve_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


class LLMWrapper(nn.Module):
    """LoRA-wrapped Qwen2.5-7B-Instruct with soft-token injection."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        # 延迟导入：transformers / peft 在服务器才安装
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        model_path = cfg.local_path if Path(cfg.local_path).exists() else cfg.name
        dtype = _resolve_dtype(cfg.torch_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        )

        # 冻结 base，再叠 LoRA
        for p in base.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            bias=cfg.lora.bias,
            target_modules=list(cfg.lora.target_modules),
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base, lora_cfg)

        if cfg.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            # LoRA + grad ckpt 时必须打开，否则 inputs_embeds 上的图断了
            self.model.enable_input_require_grads()

        self.hidden_size: int = self.model.config.hidden_size

        # 预切 prefix / suffix
        prefix_ids, suffix_ids = self._build_prompt_ids(cfg.prompt_template, cfg.ts_placeholder)
        # 注册成 buffer，会跟着 .to(device) 一起走
        self.register_buffer("prefix_ids", prefix_ids, persistent=False)
        self.register_buffer("suffix_ids", suffix_ids, persistent=False)

    def _build_prompt_ids(self, user_text: str, placeholder: str) -> tuple[torch.Tensor, torch.Tensor]:
        # 把 user_text 包成一个 user 消息，过 chat template
        messages = [{"role": "user", "content": user_text}]
        full = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        assert placeholder in full, f"placeholder '{placeholder}' not found in chat-templated prompt"
        prefix_text, suffix_text = full.split(placeholder, 1)

        prefix = self.tokenizer(prefix_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        suffix = self.tokenizer(suffix_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        return prefix, suffix

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        # 通过 LoRA 包装后访问 base 的 embed_tokens
        return self.model.get_input_embeddings()(ids)

    def forward(self, soft_tokens: torch.Tensor) -> torch.Tensor:
        """
        soft_tokens: (B, N, hidden_size)
        return:      (B, N, hidden_size)  -- soft token 位置的最后一层 hidden
        """
        b, n, d = soft_tokens.shape
        assert d == self.hidden_size, f"projector output {d} != llm hidden {self.hidden_size}"

        device = soft_tokens.device
        prefix_ids = self.prefix_ids.unsqueeze(0).expand(b, -1).to(device)   # (B, Lp)
        suffix_ids = self.suffix_ids.unsqueeze(0).expand(b, -1).to(device)   # (B, Ls)

        prefix_emb = self._embed(prefix_ids).to(soft_tokens.dtype)           # (B, Lp, D)
        suffix_emb = self._embed(suffix_ids).to(soft_tokens.dtype)           # (B, Ls, D)

        inputs_embeds = torch.cat([prefix_emb, soft_tokens, suffix_emb], dim=1)  # (B, Lp+N+Ls, D)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        last_hidden = out.hidden_states[-1]                                  # (B, L, D)
        lp = self.prefix_ids.size(0)
        return last_hidden[:, lp : lp + n, :]                                # (B, N, D)
