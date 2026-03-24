run:
	uvicorn src.server:app --host 0.0.0.0 --port 8000

dev:
	uvicorn src.server:app --host 0.0.0.0 --port 8000 --reload
