# BERT NER Application

A modern Named Entity Recognition (NER) application using BERT, FastAPI, and Docker.

## Features

- **BERT-based NER**: State-of-the-art entity extraction using pre-trained BERT models
- **FastAPI Backend**: Modern, fast Python web framework with automatic API documentation
- **Multiple Models**: Support for BERT, RoBERTa, and multilingual models
- **Web Interface**: Clean, responsive frontend for text analysis
- **Docker Support**: Easy deployment with Docker and Docker Compose
- **RESTful API**: Well-documented API with Swagger/OpenAPI integration
- **Entity Types**: Recognizes Persons (PER), Locations (LOC), Organizations (ORG), and Miscellaneous (MISC)

## Tech Stack

### Backend
- **FastAPI** - Modern, fast web framework for building APIs
- **Transformers** - Hugging Face library for BERT models
- **PyTorch** - Deep learning framework
- **Uvicorn** - ASGI server

### Frontend
- **HTML5/CSS3** - Modern responsive UI
- **Vanilla JavaScript** - No framework dependencies

### DevOps
- **Docker** - Containerization
- **Docker Compose** - Multi-container orchestration

## Quick Start

### Using Docker (Recommended)

1. **Clone the repository**:
```bash
git clone <repository-url>
cd bert-ner-app
```

2. **Start the application**:
```bash
docker-compose up -d
```

3. **Access the application**:
- Web Interface: http://localhost:8000
- API Documentation: http://localhost:8000/docs
- API Health Check: http://localhost:8000/api/health

### Using Python (Development)

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Set environment variables** (optional):
```bash
cp .env.example .env
# Edit .env with your settings
```

3. **Run the application**:
```bash
python -m src.api.main
```

The API will be available at http://localhost:8000

## API Usage

### Extract Entities

**Endpoint**: `POST /api/ner/extract`

**Request**:
```json
{
  "text": "Barack Obama was born in Hawaii.",
  "model": "bert-base"
}
```

**Response**:
```json
{
  "text": "Barack Obama was born in Hawaii.",
  "entities": [
    {
      "text": "Barack Obama",
      "label": "PER",
      "start": 0,
      "end": 12,
      "confidence": 0.998
    },
    {
      "text": "Hawaii",
      "label": "LOC",
      "start": 25,
      "end": 31,
      "confidence": 0.997
    }
  ],
  "model": "bert-base",
  "processing_time_ms": 245.5
}
```

### Batch Extraction

**Endpoint**: `POST /api/ner/extract-batch`

**Request**:
```json
{
  "texts": [
    "Barack Obama visited Paris.",
    "Apple Inc. is in California."
  ],
  "model": "bert-base"
}
```

### Available Models

- `bert-base`: Lightweight BERT model (~440MB)
- `bert-large`: More accurate BERT model (~440MB)
- `roberta`: RoBERTa large model (~1.4GB)
- `multilingual`: Support for 40+ languages (~680MB)

## Entity Types

| Label | Type | Examples |
|-------|------|----------|
| **PER** | Person | "Barack Obama", "María García" |
| **LOC** | Location | "Paris", "Spain", "Rio Amazonas" |
| **ORG** | Organization | "Google", "UN", "NASA" |
| **MISC** | Miscellaneous | "Spanish", "Islam", "World Cup" |

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | 0.0.0.0 | API host address |
| `API_PORT` | 8000 | API port |
| `DEFAULT_MODEL` | bert-base | Default NER model |
| `LOG_LEVEL` | INFO | Logging level |
| `ENABLE_CACHE` | true | Enable response caching |
| `CORS_ORIGINS` | * | CORS allowed origins |

See `.env.example` for all available options.

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_api.py

# Run with coverage
pytest --cov=src tests/
```

### Project Structure

```
bert-ner-app/
├── src/
│   ├── api/
│   │   ├── main.py          # FastAPI application
│   │   ├── routes/
│   │   │   └── ner.py       # NER endpoints
│   │   └── schemas/
│   │       └── ner.py       # Pydantic models
│   ├── nlp/
│   │   ├── bert_ner.py      # BERT wrapper
│   │   └── config.py        # NLP configuration
│   ├── core/
│   │   └── config.py        # Core configuration
│   └── utils/
│       └── logging.py       # Logging setup
├── frontend/
│   ├── index.html           # Web interface
│   ├── styles.css           # Styles
│   └── app.js               # Frontend logic
├── tests/
│   ├── test_api.py          # API tests
│   └── test_ner.py          # Model tests
├── requirements.txt         # Python dependencies
├── Dockerfile              # Docker image
├── docker-compose.yml      # Docker Compose config
└── README.md               # This file
```

## Docker Compose Profiles

### Start with Nginx reverse proxy:
```bash
docker-compose --profile with-nginx up -d
```

### Start with PostgreSQL database:
```bash
docker-compose --profile with-database up -d
```

### Start with Redis cache:
```bash
docker-compose --profile with-cache up -d
```

### Start all services:
```bash
docker-compose --profile with-nginx --profile with-database --profile with-cache up -d
```

## Performance

### Typical Performance (CPU-only)

| Model | Size | Latency | Throughput |
|-------|------|---------|------------|
| BERT Base | 440MB | 150-300ms | ~5 req/s |
| BERT Large | 440MB | 200-400ms | ~3 req/s |
| RoBERTa | 1.4GB | 300-600ms | ~2 req/s |
| Multilingual | 680MB | 250-500ms | ~3 req/s |

*Performance varies based on hardware and text length*

## Troubleshooting

### Model Download Takes Long Time

The first run will download the BERT model (440MB-1.4GB depending on model). This is cached in the Docker volume and subsequent starts will be much faster.

### Out of Memory Errors

If you encounter OOM errors:
1. Use a smaller model (bert-base instead of roberta)
2. Reduce `MAX_LENGTH` in environment variables
3. Increase Docker memory limit

### Slow Response Times

- Use GPU acceleration by setting `device: cuda` in configuration
- Implement caching for repeated queries
- Use batch processing for multiple texts

## License

This project is licensed under the MIT License.

## Acknowledgments

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [FastAPI](https://fastapi.tiangolo.com/)
- [CoNLL-2003](https://www.clips.uantwerpen.be/conll2003/ner/) dataset
