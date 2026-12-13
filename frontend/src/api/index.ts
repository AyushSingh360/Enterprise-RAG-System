import axios from 'axios';
import type { 
  IngestRequest, 
  IngestResponse, 
  QueryRequest, 
  QueryResponse, 
  DocumentsResponse,
  DocumentInfo,
  HealthResponse,
  SourceCitation,
  RetrievedContext,
} from './client';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 120000,
  headers: {
    'Content-Type': 'application/json',
  },
});

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.data?.message) {
      return Promise.reject(new Error(error.response.data.message));
    }
    if (error.response?.data?.detail) {
      return Promise.reject(new Error(error.response.data.detail));
    }
    if (error.code === 'ECONNABORTED') {
      return Promise.reject(new Error('Request timed out. The server may be busy.'));
    }
    if (!error.response) {
      return Promise.reject(new Error('Cannot connect to server. Is the backend running?'));
    }
    return Promise.reject(error);
  }
);

export const healthApi = {
  check: () => api.get<HealthResponse>('/health').then(r => r.data),
};

export const ingestApi = {
  ingest: (data: IngestRequest) => 
    api.post<IngestResponse>('/ingest', data).then(r => r.data),
  
  listDocuments: () => 
    api.get<DocumentsResponse>('/documents').then(r => r.data),
  
  deleteDocument: (id: string) => 
    api.delete(`/documents/${id}`).then(r => r.data),
  
  getDocument: (id: string) => 
    api.get<DocumentInfo>(`/documents/${id}`).then(r => r.data),
};

export const queryApi = {
  query: (data: QueryRequest) => 
    api.post<QueryResponse>('/query', data).then(r => r.data),
};

export type { 
  IngestRequest, 
  IngestResponse, 
  QueryRequest, 
  QueryResponse, 
  DocumentsResponse,
  DocumentInfo,
  HealthResponse,
  SourceCitation,
  RetrievedContext,
};

export default api;