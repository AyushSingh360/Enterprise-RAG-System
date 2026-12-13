import { useState, useCallback } from 'react';
import { 
  FileText, 
  Loader2, 
  AlertCircle, 
  Trash2, 
  ChevronDown, 
  ChevronUp,
  Search,
  X,
  Plus,
} from 'lucide-react';
import { Button } from './ui/Button';
import { Input } from './ui/Input';
import { Card } from './ui/Card';
import { Badge, StatusIndicator } from './ui/Badge';
import { cn, formatDate } from '../lib/utils';
import { useDocuments, useDeleteDocument } from '../hooks/useApi';
import { type DocumentInfo } from '../api/client';

interface DocumentListProps {
  onRefresh?: () => void;
}

const getTypeLabel = (type: string) => {
  const labels = { pdf: 'PDF', docx: 'DOCX', markdown: 'Markdown' };
  return labels[type as keyof typeof labels] || type;
};

const getTypeIcon = (type: string) => {
  switch (type) {
    case 'pdf': return <FileText className="h-5 w-5 text-red-400" />;
    case 'docx': return <FileText className="h-5 w-5 text-blue-400" />;
    case 'markdown': return <FileText className="h-5 w-5 text-green-400" />;
    default: return <FileText className="h-5 w-5 text-fg-muted" />;
  }
};

export const DocumentList = ({ onRefresh }: DocumentListProps) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [filterType, setFilterType] = useState<'all' | 'pdf' | 'docx' | 'markdown'>('all');
  const [expandedDoc, setExpandedDoc] = useState<string | null>(null);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const { data: documentsData, isLoading, error, refetch } = useDocuments();
  const { mutate: deleteMutate, isPending: isDeleting } = useDeleteDocument();

  const documents = documentsData?.documents || [];
  const total = documentsData?.total || 0;

  const filteredDocs = documents.filter(doc => {
    const matchesSearch = doc.source.toLowerCase().includes(searchQuery.toLowerCase()) ||
      Object.values(doc.metadata).some(v => String(v).toLowerCase().includes(searchQuery.toLowerCase()));
    const matchesType = filterType === 'all' || doc.document_type === filterType;
    return matchesSearch && matchesType;
  });

  const handleDelete = (id: string) => {
    setShowDeleteConfirm(id);
  };

  const confirmDelete = (id: string) => {
    setDeletingId(id);
    deleteMutate(id, {
      onSuccess: () => {
        setShowDeleteConfirm(null);
        setDeletingId(null);
        onRefresh?.();
      },
      onError: () => {
        setDeletingId(null);
      },
    });
  };

  if (isLoading) {
    return (
      <Card className="p-8 text-center">
        <Loader2 className="h-8 w-8 animate-spin text-accent mx-auto mb-3" />
        <p className="text-fg-muted">Loading documents...</p>
      </Card>
    );
  }

  if (error) {
    return (
      <Card className="p-8 text-center border-danger/30">
        <AlertCircle className="h-8 w-8 text-danger mx-auto mb-3" />
        <p className="text-danger font-medium">Failed to load documents</p>
        <p className="text-sm text-fg-muted mt-1">{error.message}</p>
        <Button variant="outline" size="sm" onClick={() => refetch()} className="mt-4">
          Retry
        </Button>
      </Card>
    );
  }

  if (documents.length === 0) {
    return (
      <Card className="p-12 text-center" variant="bordered">
        <FileText className="h-16 w-16 text-fg-subtle mx-auto mb-4 opacity-50" />
        <h3 className="text-lg font-medium text-fg mb-1">No documents yet</h3>
        <p className="text-fg-muted text-sm mb-6">Ingest your first document to get started</p>
        <Button variant="primary" onClick={onRefresh} className="w-auto">
          <Plus className="h-4 w-4" />
          Ingest Document
        </Button>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      {/* Header with Search & Filter */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="flex-1 max-w-md relative">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-fg-subtle" />
          <Input
            placeholder="Search documents..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="pl-10"
          />
        </div>
        <div className="flex items-center gap-2">
          <select
            value={filterType}
            onChange={(e) => setFilterType(e.target.value as typeof filterType)}
            className="px-3 py-2 bg-bg-elevated border border-bg-border rounded-lg text-sm text-fg focus:outline-none focus:ring-2 focus:ring-accent appearance-none bg-[url('data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%2212%22 height=%2212%22 viewBox=%220 0 12 12%22><path fill=%22%237a7d8a%22 d=%22M6 8L2 4h8z%22/>')] bg-no-repeat bg-[right_8px_center] pr-8"
          >
            <option value="all">All Types</option>
            <option value="pdf">PDF</option>
            <option value="docx">DOCX</option>
            <option value="markdown">Markdown</option>
          </select>
          <Button variant="ghost" size="sm" onClick={() => refetch()}>
            <Loader2 className="h-4 w-4" />
          </Button>
        </div>
      </div>

      {/* Stats */}
      <div className="flex flex-wrap items-center gap-3 text-sm text-fg-muted">
        <span>{filteredDocs.length} of {total} documents</span>
        <div className="flex flex-wrap gap-2">
          {['pdf', 'docx', 'markdown'].map(type => (
            <Badge key={type} variant="outline" size="sm" dot>
              {documents.filter(d => d.document_type === type).length} {getTypeLabel(type)}
            </Badge>
          ))}
        </div>
      </div>

      {/* Document List */}
      <div className="space-y-3" role="list">
        {filteredDocs.map(doc => (
          <DocumentCard
            key={doc.document_id}
            doc={doc}
            isExpanded={expandedDoc === doc.document_id}
            onToggle={() => setExpandedDoc(expandedDoc === doc.document_id ? null : doc.document_id)}
            onDelete={handleDelete}
            isDeleting={deletingId === doc.document_id}
          />
        ))}
      </div>

      {/* Delete Confirmation Modal */}
      {showDeleteConfirm && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm animate-fade-in">
          <Card className="w-full max-w-md p-6 animate-scale-in">
            <div className="flex items-center gap-3 mb-4">
              <div className="p-2 bg-danger/10 rounded-lg text-danger">
                <AlertCircle className="h-5 w-5" />
              </div>
              <h3 className="text-lg font-semibold text-fg">Delete Document</h3>
            </div>
            <p className="text-fg-muted text-sm mb-6">
              Are you sure you want to delete <strong className="text-fg">{documents.find(d => d.document_id === showDeleteConfirm)?.source}</strong>?
              This action cannot be undone.
            </p>
            <div className="flex gap-3 justify-end">
              <Button variant="ghost" onClick={() => setShowDeleteConfirm(null)} disabled={isDeleting}>
                Cancel
              </Button>
              <Button variant="danger" onClick={() => confirmDelete(showDeleteConfirm!)} loading={isDeleting}>
                <Trash2 className="h-4 w-4" />
                Delete
              </Button>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
};

interface DocumentCardProps {
  doc: DocumentInfo;
  isExpanded: boolean;
  onToggle: () => void;
  onDelete: (id: string) => void;
  isDeleting: boolean;
}

const DocumentCard = ({ doc, isExpanded, onToggle, onDelete, isDeleting }: DocumentCardProps) => {
  const getTypeIcon = (type: string) => {
    switch (type) {
      case 'pdf': return <FileText className="h-5 w-5 text-red-400" />;
      case 'docx': return <FileText className="h-5 w-5 text-blue-400" />;
      case 'markdown': return <FileText className="h-5 w-5 text-green-400" />;
      default: return <FileText className="h-5 w-5 text-fg-muted" />;
    }
  };

  return (
    <Card 
      className={cn(
        'overflow-hidden transition-all duration-300',
        isExpanded && 'shadow-card-hover border-accent/30'
      )}
      variant="bordered"
    >
      <div className="p-4">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3 flex-1 min-w-0 cursor-pointer" onClick={onToggle}>
            <div className="p-2 bg-bg-elevated rounded-lg flex-shrink-0">
              {getTypeIcon(doc.document_type)}
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <h4 className="font-medium text-fg truncate">{doc.source}</h4>
                <Badge variant="outline" size="sm" dot>{getTypeLabel(doc.document_type)}</Badge>
                <Badge variant="info" size="sm">{doc.chunk_count} chunks</Badge>
              </div>
              <p className="text-sm text-fg-muted mt-1 truncate">
                Ingested {formatDate(doc.ingested_at)}
              </p>
            </div>
          </div>
          
          <div className="flex items-center gap-1 flex-shrink-0">
            <Button
              variant="ghost"
              size="sm"
              onClick={(e) => { e.stopPropagation(); onDelete(doc.document_id); }}
              disabled={isDeleting}
              aria-label="Delete document"
              className="text-danger hover:text-danger hover:bg-danger/10"
            >
              <Trash2 className="h-4 w-4" />
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={(e) => { e.stopPropagation(); onToggle(); }}
              aria-label={isExpanded ? 'Collapse' : 'Expand'}
            >
              <ChevronDown className={cn('h-4 w-4 transition-transform', isExpanded && 'rotate-180')} />
            </Button>
          </div>
        </div>

        {/* Expanded Content */}
        {isExpanded && (
          <div className="mt-4 pt-4 border-t border-bg-border animate-fade-in space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <p className="text-xs font-medium text-fg-subtle uppercase tracking-wider mb-1">Document ID</p>
                <code className="text-sm font-mono text-fg-muted bg-bg-elevated px-2 py-1 rounded break-all block">
                  {doc.document_id}
                </code>
              </div>
              <div>
                <p className="text-xs font-medium text-fg-subtle uppercase tracking-wider mb-1">Type</p>
                <p className="text-sm text-fg">{getTypeLabel(doc.document_type)}</p>
              </div>
            </div>

            {Object.keys(doc.metadata).length > 0 && (
              <div>
                <p className="text-xs font-medium text-fg-subtle uppercase tracking-wider mb-2">Metadata</p>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(doc.metadata).map(([key, value]) => (
                    <Badge key={key} variant="outline" size="sm">
                      <span className="text-fg-subtle">{key}:</span> {String(value)}
                    </Badge>
                  ))}
                </div>
              </div>
            )}

            <div className="flex items-center gap-2 pt-2 border-t border-bg-border">
              <Button variant="outline" size="sm">
                <Eye className="h-4 w-4" />
                View Chunks
              </Button>
              <Button variant="secondary" size="sm">
                Query this doc
              </Button>
            </div>
          </div>
        )}
      </div>
    </Card>
  );
};

import { Eye } from 'lucide-react';