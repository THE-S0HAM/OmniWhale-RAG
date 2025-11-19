# OmniWhale-RAG

**Generalized, Offline-First Multimodal AI System**

OmniWhale-RAG is a cutting-edge multimodal RAG (Retrieval-Augmented Generation) system designed to run efficiently on Intel Lunar Lake hardware while maintaining scalability to enterprise server clusters. Built with a "Write Once, Run Anywhere" philosophy, it seamlessly handles both text and visual data in a unified vector space.

## 🚀 Key Features

- **Multimodal Intelligence**: Process PDFs, images, charts, and text documents in a single unified system
- **Local-First Architecture**: Runs entirely offline on your Intel Lunar Lake laptop with NPU/GPU acceleration
- **Scalable Design**: Seamlessly transition from Milvus Lite (local) to Milvus Cluster (distributed) without code changes
- **Hardware Optimized**: Leverages Intel Arc 130V GPU and NPU for efficient AI inference
- **Modern Stack**: FastAPI backend + Next.js 14 frontend with TypeScript and ShadCN UI
- **Privacy-Focused**: All processing happens locally - your data never leaves your machine

## 🛠️ Tech Stack

### Backend
- **FastAPI**: High-performance async Python web framework
- **LlamaIndex**: RAG orchestration and document processing
- **Ollama**: Local LLM inference with Llama 3.2 Vision
- **Milvus**: Vector database (Lite for local, Cluster for distributed)
- **Nomic-Embed**: Unified text and vision embeddings

### Frontend
- **Next.js 14**: React framework with App Router
- **TypeScript**: Type-safe development
- **ShadCN UI**: Beautiful, accessible component library
- **Tailwind CSS**: Utility-first styling
- **React Markdown**: Rich markdown rendering with code highlighting

### Hardware Optimization
- **Intel Core Ultra 5 (Lunar Lake)**: Target platform
- **Arc 130V Graphics**: GPU acceleration for LLM inference
- **NPU**: Dedicated AI acceleration for embeddings
- **4-bit Quantization**: Efficient model loading within 32GB RAM

## 📋 Prerequisites

- Intel Core Ultra 5 (Lunar Lake) laptop or compatible hardware
- Python 3.10+
- Node.js 18+
- Ollama installed and running
- 32GB RAM recommended

## 🚦 Quick Start

For detailed setup instructions, see [docs/USER_SETUP_GUIDE.md](docs/USER_SETUP_GUIDE.md)

### 1. Install Ollama and Models

```bash
# Install Ollama (visit https://ollama.ai)
# Pull required models
ollama pull llama3.2-vision
ollama pull nomic-embed-text
```

### 2. Backend Setup

```bash
cd app/backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

### 3. Frontend Setup

```bash
cd app/frontend
npm install
cp .env.local.example .env.local
npm run dev
```

### 4. Access the Application

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

## 📚 Usage

1. **Upload Documents**: Use the Upload tab to ingest PDFs, images, or text files
2. **Ask Questions**: Switch to the Chat tab and ask questions about your documents
3. **View Sources**: See which documents were used to generate each response
4. **Multimodal Queries**: Ask questions that span both text and visual content

## 🏗️ Architecture

```
┌─────────────────┐
│  Next.js UI     │
│  (Port 3000)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  FastAPI        │
│  (Port 8000)    │
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌──────────┐
│ Milvus │ │  Ollama  │
│  Lite  │ │  +LLM    │
└────────┘ └──────────┘
```

## 🔧 Configuration

### Backend Configuration (`.env`)

- `OLLAMA_URL`: Ollama server URL (default: http://localhost:11434)
- `MILVUS_PATH`: Path to Milvus Lite database
- `USE_MILVUS_CLUSTER`: Switch to distributed Milvus
- `EMBEDDING_MODEL_TEXT`: Text embedding model
- `EMBEDDING_MODEL_VISION`: Vision embedding model

### Frontend Configuration (`.env.local`)

- `NEXT_PUBLIC_API_URL`: Backend API URL (default: http://localhost:8000)

## 🎯 Hardware Optimization

OmniWhale-RAG is specifically optimized for Intel Lunar Lake:

- **GPU Offloading**: LLM inference runs on Arc 130V via Ollama/IPEX
- **NPU Utilization**: Background embedding generation leverages NPU
- **Memory Management**: 4-bit quantization keeps models within 32GB RAM
- **Efficient Inference**: Hardware-aware model loading and execution

## 📖 Documentation

- [User Setup Guide](docs/USER_SETUP_GUIDE.md): Detailed installation and configuration
- [API Documentation](http://localhost:8000/docs): Interactive API docs (when running)

## 🤝 Contributing

This is a demonstration project showcasing multimodal RAG on Intel Lunar Lake hardware. Feel free to fork and adapt for your needs.

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- Intel for Lunar Lake hardware and optimization tools
- Ollama team for local LLM inference
- LlamaIndex for RAG orchestration
- Milvus for vector database capabilities
- Nomic AI for unified embeddings

---

**Built with ❤️ for Intel Lunar Lake**
