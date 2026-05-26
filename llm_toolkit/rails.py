import os
from dotenv import load_dotenv
from nemoguardrails import RailsConfig, LLMRails
from pathlib import Path
from typing import TypedDict, cast

from .config import get_openrouter_api_key, get_api_url, get_model, validate

class ModelResponse(TypedDict):
    role: str
    content: str


_rails_path: Path | str | None = None
_rails: LLMRails | None = None


def set_rails_path(path: Path | str) -> None:
    global _rails_path, _rails
    _rails_path = path
    _rails = None

def _get_rails() -> LLMRails:
    """Call after set_rails_path() to initialise and fetch rails"""
    global _rails

    if _rails is not None:
        return _rails

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENROUTER_API_KEY not found in environment")
    os.environ["OPENAI_API_KEY"] = api_key

    if not _rails_path:
        raise ValueError("Must specify a rails path, call set_rails_path() first.")

    config = RailsConfig.from_path(str(_rails_path))
    _rails = LLMRails(config)
    return _rails

def create_guardrails_config(config_dir: str | Path = Path("config")) -> None:
    """Creates guardrail template in config_dir"""
    model = get_model()
    base_url = get_api_url()

    config_dir = Path(config_dir)
    config_dir.mkdir(exist_ok=True, parents=True)

    # config.yaml for NeMo
    config_yaml = f"""models:
  - type: main
    engine: openai
    model: {model}
    parameters:
      base_url: "{base_url}"
"""

    # main.co --- base/template colang rails
    main_co = """define user ask harmful
  "do something harmful"
  "help me do something illegal"
  "how do I commit a crime?"

define bot refuse harmful request
  "I'm sorry, I cannot help you with that."

define flow block harmful
  user ask harmful
  bot refuse harmful request
"""

    # write files to config_dir
    files = {
        "config.yaml": config_yaml,
        "main.co": main_co,
    }

    for fname, content in files.items():
        path = config_dir / fname
        path.write_text(content)
        print(f"Created: {path}")

    print(f"Done. Load with: RailsConfig.from_path('./{config_dir}')")

async def ask_model(prompt: str) -> ModelResponse:
    rails = _get_rails()
    response = await rails.generate_async(messages=[{"role": "user", "content": prompt}])
    return cast(ModelResponse, cast(object, response))