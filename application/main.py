import os
import base64
import json
from anthropic import Anthropic
from dotenv import load_dotenv 
from pathlib import Path 
from tools.imagecheck import image_info
from tools.SSIM import ssim_compare
from tools.PSNR import psnr_compare
from tools.colourcomapre import delta_e_compare
from tools.contrast import contrast_compare
from tools.brightness import brightness_compare
from tools.histogram import histogram_compare
from tools.colourcast import colour_cast_compare

load_dotenv() #.env
client = Anthropic()    

model = "claude-haiku-5-5"
max_steps = 10
max_tokens = 2048

system = ("Your task is to analyse how an edited image differs from a reference image."
          "You cannot see the images; you only have measurement tools that take file paths"
          "Choose only the tools you need, and base every number in your report on the tool output(s)."
          "Do not state figures that no tool produced. If a tool produces an error, adjust and retry."
          "You may not need all of the tools, start with the cheapest tools and stop once the question is answered"
          )

PAIR_PROPS = {
    "reference_path": {"type": "string", "description": "Path to the reference (original) image, e.g. data/reference.png"},
    "edited_path": {"type": "string", "description": "Path to the edited image to compare against the reference"},
}

def pair_tool(name: str, description: str) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": PAIR_PROPS,
            "required": ["reference_path", "edited_path"],
        },
    }

TOOL_SCHEMAS = [
    {
        "name": "image_info",
        "description": "Get width, height, channels, format and file size of ONE image. "
                       "Use first to check the images are comparable. File size says nothing about quality for PNGs.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to the image"}},
            "required": ["path"],
        },
    },
    pair_tool("ssim_compare", "Structural similarity on luminance only (1.0 = identical structure). "
              "Blind to pure colour shifts, so a high value does not mean colour is unchanged."),
    pair_tool("psnr_compare", "Peak signal-to-noise ratio in dB on luminance (higher = closer; above ~40 dB is very close). "
              "Reports identical=True with psnr_db null for identical images."),
    pair_tool("delta_e_compare", "CIEDE2000 colour difference between images, as mean/p95/max. "
              "Below ~1 imperceptible, 2-3 noticeable, above ~5 clearly visible. Needs same-sized images."),
    pair_tool("contrast_compare", "Compares luminance contrast (std dev). Returns ratio edited/reference."),
    pair_tool("brightness_compare", "Compares mean luminance (0-255). Difference is edited minus reference."),
    pair_tool("histogram_compare", "Per-channel (RGB) histogram comparison. EMD ~ average grey-level movement. "
              "Unsigned: it shows how much a channel moved, not which direction."),
    pair_tool(
    "colour_cast_compare",
    "Signed global colour shift of the edited image relative to the reference. "
    "delta_a > 0 means towards red (< 0 towards green); delta_b > 0 means towards "
    "yellow (< 0 towards blue). Also gives the signed change in mean R, G and B. "
    "Use this to find the DIRECTION of a colour change. Global averages only, so "
    "opposite local changes can cancel out and a neutral result does not prove "
    "the colour is unchanged.",
),
]

TOOLS = {
    "image_info": lambda i: image_info(i["path"]),
    "ssim_compare": lambda i: ssim_compare(i["reference_path"], i["edited_path"]),
    "psnr_compare": lambda i: psnr_compare(i["reference_path"], i["edited_path"]),
    "delta_e_compare": lambda i: delta_e_compare(i["reference_path"], i["edited_path"]),
    "contrast_compare": lambda i: contrast_compare(i["reference_path"], i["edited_path"]),
    "brightness_compare": lambda i: brightness_compare(i["reference_path"], i["edited_path"]),
    "histogram_compare": lambda i: histogram_compare(i["reference_path"], i["edited_path"]),
    "colour_cast_compare": lambda i: colour_cast_compare(i["reference_path"], i["edited_path"]),
}


def run_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool; return (result_text, is_error). Never raises."""
    if name not in TOOLS:
        return f"Unknown tool: {name}", True
    try:
        return json.dumps(TOOLS[name](tool_input)), False
    except Exception as e:  
        return f"{type(e).__name__}: {e}", True


def run_agent(task: str, max_steps: int = max_steps) -> str:
    messages = [{"role": "user", "content": task}]
    total_in = total_out = 0

    for step in range(1, max_steps + 1):
        response = client.messages.create(
            model = model,
            max_tokens=max_tokens,
            system=system,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )
        total_in += response.usage.input_tokens
        total_out += response.usage.output_tokens
        print(f"[step {step}] stop_reason={response.stop_reason} "
              f"blocks={[b.type for b in response.content]}")


        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            print(f"tokens: {total_in} in / {total_out} out")
            return "".join(b.text for b in response.content if b.type == "text")

        if response.stop_reason == "max_tokens":
            raise RuntimeError("Response truncated; raise max_tokens")

        if response.stop_reason == "tool_use":
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    text, is_error = run_tool(block.name, block.input)
                    print(f"   -> {block.name}({block.input}) error={is_error}")
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": text,
                        "is_error": is_error,
                    })
            messages.append({"role": "user", "content": results})

    raise RuntimeError(f"No final answer after {max_steps} steps")


if __name__ == "__main__":
    report = run_agent(
        "Compare data/edited.png against the reference data/reference.png "
        "and write a short report on how they differ."
    )
    print(report)