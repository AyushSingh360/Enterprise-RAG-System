import axios, { type AxiosError, type AxiosInstance, type InternalAxiosRequestConfig } from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

class ApiClient {
  private client: AxiosInstance;

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      timeout: 120000,
      headers: {
        'Content-Type': 'application/json',
      },
    });

    this.client.interceptors.request.use(
      (config: InternalAxiosRequestConfig) => {
        const requestId = crypto.randomUUID().slice(0, 8);
        config.headers['X-Request-ID'] = requestId;
        return config;
      },
      (error) => Promise.reject(error)
    );

    this.client.interceptors.response.use(
      (response) => response,
      (error: AxiosError) => {
        if (error.response?.status === 422) {
          const data = error.response.data as { detail?: string; errors?: unknown };
          const message = data.detail || data.errors || 'Validation error';
          return Promise.reject(new Error(message as string));
        }
        if (error.response?.status === 500) {
          return Promise.reject(new Error('Server error. Please try again.'));
        }
        if (error.code === 'ECONNABORTED' || error.code === 'ERR_NETWORK') {
          return Promise.reject(new Error('Connection failed. Is the API server running?'));
        }
        const message = (error.response?.data as { message?: string })?.message || error.message;
        return Promise.reject(new Error(message));
      }
    );
  }

  async healthCheck() {
    const { data } = await this.client.get<HealthResponse>('/health');
    return data;
  }

  async ingestDocument(request: IngestRequest) {
    const { data } = await this.client.post<IngestResponse>('/ingest', request);
    return data;
  }

  async query(request: QueryRequest) {
    const { data } = await this.client.post<QueryResponse>('/query', request);
    return data;
  }

  async getDocuments() {
    const { data } = await this.client.get<DocumentsResponse>('/documents');
    return data;
  }

  async deleteDocument(documentId: string) {
    const { data } = await this.client.delete(`/documents/${documentId}`);
    return data;
  }

  getClient() {
    return this.client;
  }
}

export const api = new ApiClient();

export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  version: string;
  timestamp: string;
  components: {
    embeddings: 'healthy' | 'unhealthy';
    vector_store: 'healthy' | 'unhealthy';
    llm: 'healthy' | 'unhealthy';
  };
}

export interface IngestRequest {
  document_type: 'pdf' | 'docx' | 'markdown';
  file_path?: string;
  content?: string;
  metadata?: Record<string, unknown>;
}

export interface DocumentInfo {
  document_id: string;
  source: string;
  document_type: string;
  chunk_count: number;
  ingested_at: string;
  metadata: Record<string, unknown>;
}

export interface IngestResponse {
  success: boolean;
  message: string;
  documents: DocumentInfo[];
  total_chunks: number;
  processing_time_ms: number;
}

export interface SourceCitation {
  document_id: string;
  source: string;
  page_number: number | null;
  section: string | null;
  relevance_score: number;
  chunk_text: string;
}

export interface RetrievedContext {
  chunk_id: string;
  document_id: string;
  text: string;
  similarity_score: number;
  metadata: Record<string, unknown>;
}

export interface QueryRequest {
  question: string;
  top_k?: number;
  similarity_threshold?: number;
  include_context?: boolean;
  metadata_filter?: Record<string, unknown>;
}

export interface QueryResponse {
  success: boolean;
  answer: string;
  sources: SourceCitation[];
  context: RetrievedContext[] | null;
  confidence: number;
  query_time_ms: number;
  retrieval_time_ms: number;
  generation_time_ms: number;
}

export interface DocumentsResponse {
  documents: DocumentInfo[];
  total: number;
}