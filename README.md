# Merlion Transit Agent

A robust Singapore public transport information agent built with LangGraph that connects to LTA DataMall APIs to provide real-time transit information.

## Features

- **LangGraph Agent Architecture**: Uses a state-based graph for robust intent routing and slot filling
- **Real-time LTA DataMall Integration**: Live bus arrivals, stop information, and train disruption alerts
- **Multi-User Concurrency**: Simulates 10 concurrent users with proper async handling
- **Intelligent Stop Resolution**: Fuzzy matching for bus stop names and coordinate-based search
- **TTL Caching**: Performance optimization with time-based cache expiration
- **Error Handling**: Comprehensive retry logic and graceful degradation
- **Mock Mode**: Run without API keys for development and testing

## Setup

### Prerequisites

- Python 3.9+
- LTA DataMall API Key (get one at [https://datamall.lta.gov.sg](https://datamall.lta.gov.sg))
- OpenAI API Key

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/merlion-transit-agent.git
   cd merlion-transit-agent
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file with your API keys:
   ```
   LTA_API_KEY=your_lta_api_key_here
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Usage

### Running the Jupyter Notebook

```bash
jupyter lab notebooks/sg_transport_agent.ipynb
```

Or use VS Code with the Jupyter extension to open and run the notebook.

### Running the Python Script

```bash
python notebooks/sg_transport_agent.py
```

### Mock Mode

To run without API keys (using mock data):

```bash
# Set MOCK_MODE=true in your .env file
# Or run with environment variable:
MOCK_MODE=true python notebooks/sg_transport_agent.py
```

## Architecture

### Components

1. **Intent Router**: Classifies user queries into intents (bus_arrival, stop_info, train_alerts)
2. **Slot Extractor**: Extracts structured data from natural language queries
3. **Stop Resolver**: Maps fuzzy stop names to exact bus stop codes
4. **API Client**: Handles async HTTP requests to LTA DataMall with retries
5. **Cache Manager**: TTL-based caching for API responses
6. **Answer Synthesizer**: Formats API responses into natural language answers

### LangGraph Flow

```
Query → Intent Router → Slot Extractor → Stop Resolver → API Client → Answer Synthesizer → Response
```

## Design Decisions

1. **Async HTTP with httpx**: Chosen for modern async support and timeout handling
2. **TTL Cache with cachetools**: Simple in-memory caching with automatic expiration
3. **Fuzzy Matching with rapidfuzz**: High-performance string matching for stop names
4. **LangGraph for Agent Orchestration**: Provides state management and error recovery
5. **Structured Logging**: JSON logs for easy monitoring and debugging
6. **Graceful Degradation**: Falls back to alternative data sources when primary fails

## Deployment Considerations

### Production Readiness

- **API Rate Limiting**: Respects LTA DataMall rate limits (3 QPS)
- **Error Handling**: Comprehensive retry logic with exponential backoff
- **Monitoring**: Structured JSON logs for integration with monitoring tools
- **Caching**: Reduces API load and improves response times
- **Scalability**: Stateless design allows horizontal scaling

### Improvements for Production

1. **Redis Cache**: Replace in-memory cache with Redis for distributed deployments
2. **Container Support**: Add Dockerfile and docker-compose.yml
3. **CI/CD Pipeline**: Add GitHub Actions for testing and deployment
4. **API Gateway**: Add rate limiting and authentication layer
5. **Metrics Collection**: Prometheus integration for performance monitoring

## License

MIT

## Acknowledgments

- Land Transport Authority (LTA) Singapore for the DataMall APIs
- LangGraph team for the agent orchestration framework
