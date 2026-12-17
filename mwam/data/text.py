"""Instruction features for the PixelDiT text stream.

Reproduces the text pipeline the PixelDiT-T2I backbone was trained with:
Gemma-2-2B-IT final hidden states of a fixed system prompt followed by the
instruction, right padding, keeping the BOS token and the last 299 positions
(300 tokens, 2304 channels). The backbone was trained without a text
attention mask, so none is produced here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

SYSTEM_PROMPT = "\n".join([
    'Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:',
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
    "User Prompt: ",
])
NUM_TOKENS = 300


class TextEncoder:
    def __init__(self, path: str, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).get_decoder().to(device).eval()
        self.device = device
        self.max_length = len(self.tok.encode(SYSTEM_PROMPT)) + NUM_TOKENS - 2
        self.select = [0] + list(range(-NUM_TOKENS + 1, 0))

    @torch.no_grad()
    def __call__(self, instructions: list[str]) -> torch.Tensor:
        """[N, 300, 2304] bfloat16 features."""
        toks = self.tok([SYSTEM_PROMPT + s for s in instructions], max_length=self.max_length,
                        padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        hidden = self.model(toks.input_ids, attention_mask=toks.attention_mask)[0]
        return hidden[:, self.select]


def normalize_instruction(s: str) -> str:
    return " ".join(s.strip().split())


def main():
    ap = argparse.ArgumentParser(description="Encode instructions into a text feature cache")
    ap.add_argument("--gemma", required=True)
    ap.add_argument("--index", required=True, help="export index.json with an 'episodes' list")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    eps = json.loads(Path(args.index).read_text())["episodes"]
    instr = sorted({normalize_instruction(e["instruction"]) for e in eps})
    enc = TextEncoder(args.gemma)
    feats = {}
    for i in range(0, len(instr), 16):
        batch = instr[i:i + 16]
        out = enc(batch).cpu()
        feats.update({s: f.clone() for s, f in zip(batch, out)})
    torch.save(feats, args.out)
    print(f"encoded {len(feats)} instructions -> {args.out}")


if __name__ == "__main__":
    main()
