import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { 
  healthApi, 
  ingestApi, 
  queryApi, 
  type HealthResponse, 
  type IngestRequest, 
  type IngestResponse,
  type QueryRequest,
  type QueryResponse,
  type DocumentsResponse,
  type DocumentInfo,
} from '../api';

export const queryKeys = {
  health: ['health'] as const,
  documents: ['documents'] as const,
  document: (id: string) => ['documents', id] as const,
};

export function useHealth() {
  return useQuery({
    queryKey: queryKeys.health,
    queryFn: healthApi.check,
    refetchInterval: 30000,
    retry: 3,
    staleTime: 10000,
  });
}

export function useDocuments() {
  return useQuery({
    queryKey: queryKeys.documents,
    queryFn: ingestApi.listDocuments,
    staleTime: 30000,
  });
}

export function useDocument(id: string) {
  return useQuery({
    queryKey: queryKeys.document(id),
    queryFn: () => ingestApi.getDocument(id),
    enabled: !!id,
  });
}

export function useIngestDocument() {
  const queryClient = useQueryClient();
  
  return useMutation({
    mutationFn: (data: IngestRequest) => ingestApi.ingest(data),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.documents });
    },
  });
}

export function useDeleteDocument() {
  const queryClient = useQueryClient();
  
  return useMutation({
    mutationFn: (id: string) => ingestApi.deleteDocument(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.documents });
    },
  });
}

export function useQueryMutation() {
  return useMutation({
    mutationFn: (data: QueryRequest) => queryApi.query(data),
  });
}

export function useMockData() {
  return useQuery({
    queryKey: ['mock-data'],
    queryFn: async () => {
      await new Promise(r => setTimeout(r, 100));
      return {
        documents: [
          { document_id: 'doc_hr_policy', source: 'hr_policy.pdf', document_type: 'pdf', chunk_count: 12, ingested_at: new Date().toISOString(), metadata: { department: 'HR' } },
          { document_id: 'doc_eng_guide', source: 'engineering_guide.md', document_type: 'markdown', chunk_count: 8, ingested_at: new Date().toISOString(), metadata: { team: 'Engineering' } },
        ],
        total: 2,
      } as DocumentsResponse;
    },
    staleTime: Infinity,
  });
}