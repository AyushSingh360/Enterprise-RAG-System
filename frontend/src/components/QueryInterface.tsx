import { useState, useCallback } from 'react';
import { 
  Send, 
  Loader2, 
  Copy, 
  Check, 
  FileText, 
  AlertCircle,
  Sparkles,
  Search,
  X,
  ChevronRight,
  ChevronDown,
  Minus,
  Plus,
} from 'lucide-react';
import { Button } from './ui/Button';
import { Input, Textarea } from './ui/Input';
import { Card } from './ui/Card';
import { Badge } from './ui/Badge';
import { cn, formatTime, truncate, getConfidenceColor, getConfidenceLabel } from '../lib/utils';
import { useQueryMutation } from '../hooks/useApi';
import { type QueryResponse, type SourceCitation, type QueryRequest } from '../api/client';

interface QueryInterfaceProps {
  onQuery?: (response: QueryResponse) => void;
}

export const QueryInterface = ({ onQuery }: QueryInterfaceProps) => {
  const [question, setQuestion] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.7);
  const [includeContext, setIncludeContext] = useState(false);
  const [history, setHistory] = useState<Array<{ question: string; response: QueryResponse }>>([]);
  const [copiedSource, setCopiedSource] = useState<string | null>(null);
  
  const { mutate: queryMutate, isPending, error, reset } = useQueryMutation();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim() || isPending) return;
    
    const request: QueryRequest = {
      question: question.trim(),
      top_k: topK,
      similarity_threshold: threshold,
      include_context: includeContext,
    };
    
    queryMutate(request, {
      onSuccess: (response) => {
        setHistory(prev => [{ question: question.trim(), response }, ...prev].slice(0, 10));
        setQuestion('');
        onQuery?.(response);
      },
      onError: (err) => console.error('Query failed:', err),
    });
  };

  const copyToClipboard = (text: string, sourceId: string) => {
    navigator.clipboard.writeText(text);
    setCopiedSource(sourceId);
    setTimeout(() => setCopiedSource(null), 2000);
  };

  const renderAnswer = (answer: string, sources: SourceCitation[]) => {
    const parts = answer.split(/\[Source (\d+)\]/g);
    return (
      <div className="prose prose-invert max-w-none text-fg-muted leading-relaxed">
        {parts.map((part, i) => {
          if (i % 2 === 0) {
            return <span key={i}>{part}</span>;
          }
          const sourceIndex = parseInt(part) - 1;
          if (sourceIndex >= 0 && sourceIndex < sources.length) {
            return (
              <Badge 
                key={i} 
                variant="info" 
                size="sm" 
                className="cursor-pointer hover:opacity-80"
                onClick={() => copyToClipboard(sources[sourceIndex].chunk_text, `source-${sourceIndex}`)}
              >
                [{part}]
              </Badge>
            );
          }
          return <span key={i}>[Source {part}]</span>;
        })}
      </div>
    );
  };

  return (
    <div className="w-full max-w-3xl mx-auto space-y-6 animate-slide-up">
      {/* Query Input Card */}
      <Card className="p-6" variant="elevated">
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="sr-only">Question</label>
            <div className="relative">
              <Search className="absolute left-4 top-1/2 -translate-y-1/2 h-5 w-5 text-fg-subtle" />
              <Textarea
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask a question about your documents..."
                rows={3}
                className="pl-12 pr-16 resize-none"
                disabled={isPending}
              />
              <Button
                type="submit"
                variant="primary"
                size="sm"
                loading={isPending}
                disabled={!question.trim() || isPending}
                className="absolute right-2 top-1/2 -translate-y-1/2"
              >
                <Send className="h-4 w-4" />
              </Button>
            </div>
          </div>

          {/* Advanced Options */}
          <details className="group">
            <summary className="flex items-center justify-between cursor-pointer p-2 rounded-lg hover:bg-bg-elevated transition-colors">
              <span className="text-sm font-medium text-fg-muted flex items-center gap-2">
                <Settings className="h-4 w-4" />
                Advanced Options
              </span>
              <ChevronDown className="h-4 w-4 text-fg-subtle transition-transform group-open:rotate-180" />
            </summary>
            <div className="mt-3 p-2 border-t border-bg-border space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="text-sm font-medium text-fg-muted mb-2 block">Top K Results</label>
                  <Input
                    type="number"
                    min={1}
                    max={20}
                    value={topK}
                    onChange={(e) => setTopK(Math.max(1, Math.min(20, parseInt(e.target.value) || 5)))}
                    className="w-full"
                  />
                </div>
                <div>
                  <label className="text-sm font-medium text-fg-muted mb-2 block">Similarity Threshold</label>
                  <Input
                    type="number"
                    min={0}
                    max={1}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => setThreshold(Math.max(0, Math.min(1, parseFloat(e.target.value) || 0.7)))}
                    className="w-full"
                  />
                </div>
              </div>
              <div className="flex items-center gap-4">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includeContext}
                    onChange={(e) => setIncludeContext(e.target.checked)}
                    className="w-4 h-4 rounded border-bg-border bg-bg-elevated text-accent focus:ring-accent"
                  />
                  <span className="text-sm text-fg-muted">Include retrieved context</span>
                </label>
              </div>
            </div>
          </details>

          {/* Error Display */}
          {error && (
            <div className="p-3 bg-danger/10 border border-danger/30 rounded-lg flex items-start gap-3 animate-fade-in" role="alert">
              <AlertCircle className="h-5 w-5 text-danger mt-0.5 flex-shrink-0" />
              <div className="flex-1">
                <p className="text-sm font-medium text-danger">Query Failed</p>
                <p className="text-sm text-fg-muted mt-0.5">{error.message}</p>
              </div>
              <Button variant="ghost" size="sm" onClick={reset}>
                <X className="h-4 w-4" />
              </Button>
            </div>
          )}
        </form>
      </Card>

      {/* Latest Response */}
      {history.length > 0 && history[0].response && (
        <ResponseCard 
          response={history[0].response} 
          question={history[0].question}
          onCopy={copyToClipboard}
          copiedSource={copiedSource}
        />
      )}

      {/* History */}
      {history.length > 1 && (
        <Card className="p-4" variant="bordered">
          <div className="flex items-center justify-between mb-3">
            <h3 className="font-medium text-fg">Recent Questions</h3>
            <Button variant="ghost" size="sm" onClick={() => setHistory([])}>
              <X className="h-4 w-4" />
              Clear
            </Button>
          </div>
          <div className="space-y-2 max-h-60 overflow-y-auto">
            {history.slice(1).map((item, index) => (
              <button
                key={index}
                onClick={() => setQuestion(item.question)}
                className="w-full text-left p-3 rounded-lg bg-bg-elevated hover:bg-bg-card transition-colors text-sm text-fg-muted hover:text-fg flex items-center gap-2"
              >
                <Search className="h-4 w-4 text-fg-subtle flex-shrink-0" />
                <span className="truncate">{truncate(item.question, 80)}</span>
              </button>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
};

interface ResponseCardProps {
  response: QueryResponse;
  question: string;
  onCopy: (text: string, sourceId: string) => void;
  copiedSource: string | null;
}

const ResponseCard = ({ response, question, onCopy, copiedSource }: ResponseCardProps) => {
  const isNoAnswer = response.answer === 'Answer not found in documents.';

  if (isNoAnswer) {
    return (
      <Card className="p-6" variant="bordered">
        <div className="flex items-center gap-3 mb-4">
          <div className="p-2 bg-warning/10 rounded-lg text-warning">
            <AlertCircle className="h-5 w-5" />
          </div>
          <div>
            <h3 className="font-medium text-fg">No Answer Found</h3>
            <p className="text-sm text-fg-muted">No relevant information found in your documents.</p>
          </div>
        </div>
        
        <div className="space-y-2 text-sm">
          <div className="flex items-center gap-2 text-fg-muted">
            <Badge variant="outline" size="sm">Confidence: 0%</Badge>
            <Badge variant="outline" size="sm">Time: {formatTime(response.query_time_ms)}</Badge>
          </div>
          <p className="text-fg-subtle">
            Try lowering the similarity threshold or ingesting more relevant documents.
          </p>
        </div>
      </Card>
    );
  }

  return (
    <Card className="p-6 animate-fade-in" variant="elevated">
      {/* Question Header */}
      <div className="mb-4 p-3 bg-bg-elevated rounded-lg">
        <p className="text-xs font-medium text-fg-subtle uppercase tracking-wider mb-1">Your Question</p>
        <p className="text-fg">{question}</p>
      </div>

      {/* Answer */}
      <div className="mb-6">
        <p className="text-xs font-medium text-fg-subtle uppercase tracking-wider mb-2">Answer</p>
        <div className="prose prose-invert max-w-none text-fg leading-relaxed">
          {response.answer.split('\n').map((paragraph, i) => (
            <p key={i} className="mb-3 last:mb-0">{paragraph}</p>
          ))}
        </div>
      </div>

      {/* Sources */}
      {response.sources.length > 0 && (
        <div className="mb-4">
          <p className="text-xs font-medium text-fg-subtle uppercase tracking-wider mb-3">Sources ({response.sources.length})</p>
          <div className="space-y-2">
            {response.sources.map((source, index) => (
              <SourceCard 
                key={source.document_id}
                source={source}
                index={index}
                onCopy={onCopy}
                copied={copiedSource === `source-${index}`}
              />
            ))}
          </div>
        </div>
      )}

      {/* Metadata */}
      <div className="flex flex-wrap items-center gap-3 pt-4 border-t border-bg-border">
        <div className="flex items-center gap-1.5">
          <Badge variant={getConfidenceColor(response.confidence)} size="sm">
            Confidence: {(response.confidence * 100).toFixed(0)}%
          </Badge>
        </div>
        <div className="flex items-center gap-1.5">
          <Badge variant="outline" size="sm">Total: {formatTime(response.query_time_ms)}</Badge>
          <Badge variant="outline" size="sm">Retrieval: {formatTime(response.retrieval_time_ms)}</Badge>
          <Badge variant="outline" size="sm">Generation: {formatTime(response.generation_time_ms)}</Badge>
        </div>
      </div>
    </Card>
  );
};

interface SourceCardProps {
  source: SourceCitation;
  index: number;
  onCopy: (text: string, sourceId: string) => void;
  copied: boolean;
}

const SourceCard = ({ source, index, onCopy, copied }: SourceCardProps) => {
  return (
    <div className="p-3 bg-bg-elevated rounded-lg border border-bg-border hover:border-accent/30 transition-colors">
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-2">
            <Badge variant="info" size="sm">[{index + 1}]</Badge>
            <span className="text-sm font-medium text-fg truncate">{source.source}</span>
            {source.page_number && (
              <Badge variant="outline" size="sm">Page {source.page_number}</Badge>
            )}
            {source.section && (
              <Badge variant="outline" size="sm">§ {source.section}</Badge>
            )}
          </div>
          <p className="text-sm text-fg-muted line-clamp-2 font-mono">{source.chunk_text}</p>
          <div className="mt-2 flex items-center gap-3">
            <Badge 
              variant={source.relevance_score >= 0.8 ? 'success' : source.relevance_score >= 0.5 ? 'warning' : 'danger'} 
              size="sm"
            >
              Relevance: {(source.relevance_score * 100).toFixed(0)}%
            </Badge>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => onCopy(source.chunk_text, `source-${index}`)}
              className="h-7 px-2 text-xs"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  Copy
                </>
              )}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
};

import { Settings } from 'lucide-react';