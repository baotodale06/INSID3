curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
source .venv/bin/activate

uv add gdown==5.2.0
