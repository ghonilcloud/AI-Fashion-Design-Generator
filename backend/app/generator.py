"""Build prompts using preset tones/Kansei words and optional Gemini expansion."""
from typing import List
from pathlib import Path

from .tones import TONES, KANSEI_WORDS
from .llm_client import get_genai_client


VALID_PROMPT_STRATEGIES = {"direct", "rule_based", "llm"}

# Pinned for reproducibility (gemini-2.5-flash is no longer served to new API keys).
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TEMPERATURE = 0.2
LLM_MAX_WORDS = 40  # keeps the full prompt inside the 77-token CLIP text window used by SD and by the CLIP metric

# Shared by all strategies and placed FIRST, so (a) only the Kansei wording differs between strategies and
# (b) it survives the 77-token truncation of the diffusion text encoder.
STYLE_PREFIX = "Fashion concept illustration of a single garment, front view, plain light background. "

# Shared by every condition. The second line keeps the output to one garment: without ControlNet the models otherwise
# draw people, mannequins and multi-panel collages.
NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, ugly, bad anatomy, "
    "person, model, mannequin, body, hands, legs, multiple garments, collage, split view, cropped, text, frame, "
    "patterned background"
)


def normalize_prompt_strategy(prompt_strategy: str | None = "llm") -> str:
    """Normalize supported prompt-strategy names and aliases."""
    strategy = (prompt_strategy or "llm").strip().lower()
    aliases = {
        "gemini": "llm",
        "llm_prompt": "llm",
        "rule": "rule_based",
        "rule_based_prompt": "rule_based",
        "keywords": "direct",
    }
    strategy = aliases.get(strategy, strategy)
    if strategy not in VALID_PROMPT_STRATEGIES:
        allowed = ", ".join(sorted(VALID_PROMPT_STRATEGIES))
        raise ValueError(f"Unsupported prompt_strategy '{prompt_strategy}'. Use one of: {allowed}.")
    return strategy


def _join(words: List[str]) -> str:
    return ", ".join(w.strip().lower() for w in words if w and w.strip())


def build_direct_prompt(
    selected_tones: List[str],
    selected_kansei: List[str],
    garment_type: str | None = None,
) -> str:
    """Baseline: the user's own keywords, no expansion."""
    words = _join([garment_type or "garment", *selected_tones, *selected_kansei])
    return STYLE_PREFIX + words + "."


def build_rule_based_prompt(
    selected_tones: List[str],
    selected_kansei: List[str],
    garment_type: str | None = None,
    sketch_metadata: str | None = None,
) -> str:
    """Deterministic template: keywords placed into fixed sentences (non-LLM baseline)."""
    garment = (garment_type or "garment").strip()
    tones = _join(selected_tones) or "neutral"
    kansei = _join(selected_kansei) or "neutral"
    metadata = f" {sketch_metadata.strip()}." if sketch_metadata else ""
    return (
        f"{STYLE_PREFIX}A {garment}. Style: {tones}. "
        f"The fabric, colour and details feel {kansei}.{metadata}"
    )


def build_gemini_instruction(
    selected_tones: List[str],
    selected_kansei: List[str],
    sketch_path: str | Path = None,
    garment_type: str | None = None,
) -> str:
    """System instruction sent to Gemini together with the sketch image (logged in the prompt cache)."""
    garment_clause = f"Garment type: {garment_type}\n" if garment_type else ""
    return (
        "You write prompts for a text-to-image diffusion model that renders fashion concept illustrations "
        "from a CAD-style flat sketch. The sketch structure is supplied to the model separately, so focus on "
        "how the garment should look and feel.\n\n"
        f"{garment_clause}"
        f"Target tones: {_join(selected_tones) or 'none'}\n"
        f"Target Kansei (affective) words: {_join(selected_kansei) or 'none'}\n\n"
        "Look at the attached sketch. Then write ONE prompt that:\n"
        "1. Names the garment type and its key structural features visible in the sketch "
        "(silhouette, neckline, sleeves, closures, hem).\n"
        "2. Translates the tones and Kansei words into concrete visual attributes: colour palette, fabric, "
        "texture, finish, and small details. Choose attributes that a viewer would perceive as those feelings.\n"
        f"3. Is at most {LLM_MAX_WORDS} words, plain comma-separated phrases or one or two sentences.\n"
        "4. Does not mention backgrounds, camera, image quality, or the words 'sketch' or 'drawing'.\n"
        "Return only the prompt text."
    )


def call_gemini_for_prompt(
    instruction: str,
    sketch_path: str | Path = None,
    model: str = GEMINI_MODEL,
) -> str:
    """Call Gemini with the instruction and (if given) the cleaned sketch as a PNG."""
    from google.genai import types

    client = get_genai_client()
    contents: list = [instruction]
    if sketch_path and Path(sketch_path).exists():
        import io

        from .sketch import prepare_sketch

        buffer = io.BytesIO()
        prepare_sketch(sketch_path, size=768).save(buffer, format="PNG")
        contents.append(types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png"))

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(temperature=GEMINI_TEMPERATURE),
    )
    return (response.text or "").strip()


def refine_for_image_model(gemini_text: str) -> str:
    """Final LLM prompt: shared style prefix + Gemini text (single line)."""
    return STYLE_PREFIX + " ".join(gemini_text.split())


def build_prompt_for_strategy(
    selected_tones: List[str],
    selected_kansei: List[str],
    prompt_strategy: str = "llm",
    sketch_path: str | Path = None,
    garment_type: str | None = None,
    sketch_metadata: str | None = None,
    model: str = GEMINI_MODEL,
) -> tuple[str, str]:
    """Build the final image prompt and return `(prompt, normalized_strategy)`."""
    strategy = normalize_prompt_strategy(prompt_strategy)
    if strategy == "direct":
        return build_direct_prompt(selected_tones, selected_kansei, garment_type), strategy
    if strategy == "rule_based":
        return (
            build_rule_based_prompt(
                selected_tones,
                selected_kansei,
                garment_type=garment_type,
                sketch_metadata=sketch_metadata,
            ),
            strategy,
        )

    instruction = build_gemini_instruction(
        selected_tones, selected_kansei, sketch_path=sketch_path, garment_type=garment_type
    )
    gemini_prompt = call_gemini_for_prompt(instruction, sketch_path=sketch_path, model=model)
    return refine_for_image_model(gemini_prompt), strategy
