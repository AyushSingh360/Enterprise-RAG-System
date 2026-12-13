import { useState, useCallback, useRef } from 'react';
import { 
  FileText, 
  Upload, 
  Loader2, 
  CheckCircle, 
  AlertCircle,
  X,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  File,
  Type,
  Settings,
  Plus,
} from 'lucide-react';
import { Button } from './ui/Button';
import { Input, Textarea, Label } from './ui/Input';
import { Card } from './ui/Card';
import { Badge } from './ui/Badge';
import { cn, formatDate, formatBytes } from '../lib/utils';
import { useIngestDocument } from '../hooks/useApi';
import { type IngestResponse, type DocumentInfo } from '../api/client';
import axios from 'axios';

type IngestTab = 'file' | 'text';

interface IngestionFormProps {
  onSuccess?: (response: IngestResponse) => void;
  onError?: (error: string) => void;
}

export const IngestionForm = ({ onSuccess, onError }: IngestionFormProps) => {
  const [activeTab, setActiveTab] = useState<IngestTab>('file');
  const [file, setFile] = useState<File | null>(null);
  const [filePath, setFilePath] = useState('');
  const [textContent, setTextContent] = useState('');
  const [sourceName, setSourceName] = useState('');
  const [metadata, setMetadata] = useState<Record<string, string>>({});
  const [metadataKeys, setMetadataKeys] = useState<string[]>(['']);
  const [metadataValues, setMetadataValues] = useState<string[]>(['']);
  const [dragActive, setDragActive] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  
  const { mutate: ingest, isPending, error: ingestError, reset, isSuccess } = useIngestDocument();

  const handleFileChange = (selectedFile: File | null) => {
    setFile(selectedFile);
    setFileError(null);
    if (selectedFile) {
      const validTypes = ['application/pdf', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'text/markdown', 'text/plain'];
      const validExts = ['.pdf', '.docx', '.md', '.txt'];
      const ext = '.' + selectedFile.name.split('.').pop()?.toLowerCase();
      
      if (!validTypes.includes(selectedFile.type) && !validExts.includes(ext)) {
        setFileError('Unsupported file type. Please upload PDF, DOCX, or Markdown files.');
        setFile(null);
        return;
      }
      if (selectedFile.size > 50 * 1024 * 1024) {
        setFileError('File size exceeds 50MB limit.');
        setFile(null);
        return;
      }
      setFilePath(selectedFile.name);
      if (!sourceName) setSourceName(selectedFile.name);
    }
  };

  const handleFilePathChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const path = e.target.value;
    setFilePath(path);
    if (!sourceName) {
      const name = path.split(/[\\/]/).pop() || '';
      setSourceName(name);
    }
  };

  const handleFileDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) handleFileChange(droppedFile);
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  const updateMetadataKey = (index: number, value: string) => {
    const newKeys = [...metadataKeys];
    newKeys[index] = value;
    setMetadataKeys(newKeys);
  };

  const updateMetadataValue = (index: number, value: string) => {
    const newValues = [...metadataValues];
    newValues[index] = value;
    setMetadataValues(newValues);
  };

  const removeMetadataField = (index: number) => {
    if (metadataKeys.length <= 1) return;
    setMetadataKeys(metadataKeys.filter((_, i) => i !== index));
    setMetadataValues(metadataValues.filter((_, i) => i !== index));
  };

  const addMetadataField = () => {
    setMetadataKeys([...metadataKeys, '']);
    setMetadataValues([...metadataValues, '']);
  };

  const handleTextIngest = () => {
    if (!textContent.trim()) return;
    
    const request = {
      document_type: 'markdown' as const,
      content: textContent,
      metadata: {
        source: sourceName || 'manual_input',
        ...metadata,
      },
    };
    
    ingest(request, {
      onSuccess: (response) => {
        setTextContent('');
        setSourceName('');
        setMetadata({});
        setMetadataKeys(['']);
        setMetadataValues(['']);
        onSuccess?.(response);
      },
    });
  };

  const handleFileIngest = async () => {
    if (!file) {
      onError?.('Please select a file');
      return;
    }
    
    const meta: Record<string, unknown> = {};
    metadataKeys.forEach((key, i) => {
      if (key && metadataValues[i]) {
        meta[key] = metadataValues[i];
      }
    });
    
    const formData = new FormData();
    formData.append('file', file);
    formData.append('metadata', JSON.stringify({ source: file.name, ...meta }));
    
    try {
      const response = await axios.post<IngestResponse>('/api/ingest/upload', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      
      if (response.data.success) {
        setFile(null);
        setMetadataKeys(['']);
        setMetadataValues(['']);
        onSuccess?.(response.data);
      } else {
        onError?.(response.data.message || 'Ingestion failed');
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Upload failed';
      onError?.(message);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (activeTab === 'file') {
      handleFileIngest();
    } else {
      handleTextIngest();
    }
  };

  return (
    <div className="w-full max-w-2xl mx-auto space-y-6 animate-slide-up">
      {/* Tab Navigation */}
      <div className="flex bg-bg-elevated rounded-lg p-1" role="tablist">
        <button
          role="tab"
          aria-selected={activeTab === 'file'}
          onClick={() => setActiveTab('file')}
          className={cn(
            'flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-md text-sm font-medium transition-all',
            activeTab === 'file'
              ? 'bg-bg-card text-fg shadow-card'
              : 'text-fg-muted hover:text-fg'
          )}
        >
          <File className="h-4 w-4" />
          File Upload
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'text'}
          onClick={() => setActiveTab('text')}
          className={cn(
            'flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-md text-sm font-medium transition-all',
            activeTab === 'text'
              ? 'bg-bg-card text-fg shadow-card'
              : 'text-fg-muted hover:text-fg'
          )}
        >
          <Type className="h-4 w-4" />
          Raw Text
        </button>
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        {/* File Upload Tab */}
        {activeTab === 'file' && (
          <Card className="p-6" variant="bordered">
            <div
              className={cn(
                'relative border-2 border-dashed rounded-xl p-8 text-center transition-all',
                'hover:border-accent/50',
                file ? 'bg-accent/5 border-accent/30' : 'border-bg-border'
              )}
              onDrop={handleFileDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragOver}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.docx,.md,.txt"
                onChange={(e) => handleFileChange(e.target.files[0])}
                className="absolute inset-0 opacity-0 cursor-pointer"
                id="file-upload"
                disabled={isPending}
              />
              
              {file ? (
                <div className="flex items-center justify-center gap-4">
                  <div className={cn(
                    'p-3 rounded-xl',
                    file.type === 'application/pdf' ? 'bg-red/20 text-red' :
                    file.type.includes('word') ? 'bg-blue/20 text-blue' :
                    'bg-green/20 text-green'
                  )}>
                    <FileText className="h-8 w-8" />
                  </div>
                  <div className="text-left">
                    <p className="font-medium text-fg">{file.name}</p>
                    <p className="text-sm text-fg-muted">{formatBytes(file.size)}</p>
                  </div>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => handleFileChange(null)}
                    className="text-danger hover:text-danger"
                  >
                    <X className="h-4 w-4" />
                  </Button>
                </div>
              ) : (
                <>
                  <Upload className="h-10 w-10 text-fg-subtle mx-auto mb-3" />
                  <p className="text-fg-muted mb-1">Drag & drop a file or click to browse</p>
                  <p className="text-xs text-fg-subtle">PDF, DOCX, Markdown (.md) up to 50MB</p>
                </>
              )}
            </div>
            
            {fileError && (
              <div className="mt-3 p-3 bg-danger/10 border border-danger/30 rounded-lg text-sm text-danger flex items-center gap-2" role="alert">
                <AlertCircle className="h-4 w-4 flex-shrink-0" />
                {fileError}
              </div>
            )}

            {/* Metadata Fields */}
            <details className="group mt-4">
              <summary className="flex items-center justify-between cursor-pointer p-2 rounded-lg hover:bg-bg-elevated transition-colors">
                <span className="text-sm font-medium text-fg-muted flex items-center gap-2">
                  <Settings className="h-4 w-4" />
                  Metadata (Optional)
                </span>
                <ChevronDown className="h-4 w-4 text-fg-subtle transition-transform group-open:rotate-180" />
              </summary>
              <div className="mt-3 space-y-3 p-2 border-t border-bg-border">
                <div className="flex gap-2">
                  <Input
                    value={metadataKeys[0]}
                    onChange={(e) => updateMetadataKey(0, e.target.value)}
                    placeholder="Key (e.g., department)"
                    className="flex-1"
                  />
                  <Input
                    value={metadataValues[0]}
                    onChange={(e) => updateMetadataValue(0, e.target.value)}
                    placeholder="Value (e.g., Engineering)"
                    className="flex-1"
                  />
                  <Button type="button" variant="secondary" size="sm" onClick={addMetadataField}>
                    Add
                  </Button>
                </div>
                {metadataKeys.slice(1).map((_, index) => (
                  <div key={index} className="flex gap-2">
                    <Input
                      placeholder="Key"
                      value={metadataKeys[index + 1]}
                      onChange={(e) => updateMetadataKey(index + 1, e.target.value)}
                      className="flex-1"
                    />
                    <Input
                      placeholder="Value"
                      value={metadataValues[index + 1]}
                      onChange={(e) => updateMetadataValue(index + 1, e.target.value)}
                      className="flex-1"
                    />
                    <Button
                      variant="ghost"
                      size="sm"
                      type="button"
                      onClick={() => removeMetadataField(index + 1)}
                      className="h-7 w-7 p-0"
                    >
                      <X className="h-3 w-3" />
                    </Button>
                  </div>
                ))}
              </div>
            </details>

            <Button type="submit" variant="primary" fullWidth loading={isPending} disabled={!file && !filePath || isPending} className="mt-4">
              <Upload className="h-4 w-4" />
              {isPending ? 'Ingesting...' : 'Ingest Document'}
            </Button>
          </Card>
        )}

        {/* Raw Text Tab */}
        {activeTab === 'text' && (
          <Card className="p-6" variant="bordered">
            <div className="space-y-4">
              <div className="space-y-2">
                <Label>Markdown Content</Label>
                <Textarea
                  value={textContent}
                  onChange={(e) => setTextContent(e.target.value)}
                  placeholder="# Document Title\n\nYour markdown content here...\n\n## Section\n\nContent with **formatting** and `code`."
                  rows={8}
                  className="font-mono text-sm"
                  disabled={isPending}
                />
              </div>
              
              <div className="space-y-2">
                <Label>Source Name (optional)</Label>
                <Input
                  value={sourceName}
                  onChange={(e) => setSourceName(e.target.value)}
                  placeholder="e.g., company_policy, meeting_notes"
                  disabled={isPending}
                />
              </div>

              {/* Advanced Options */}
              <details className="group">
                <summary className="flex items-center justify-between cursor-pointer p-2 rounded-lg hover:bg-bg-elevated transition-colors">
                  <span className="text-sm font-medium text-fg-muted flex items-center gap-2">
                    <Settings className="h-4 w-4" />
                    Metadata (Optional)
                  </span>
                  <ChevronDown className="h-4 w-4 text-fg-subtle transition-transform group-open:rotate-180" />
                </summary>
                <div className="mt-3 space-y-3 p-2 border-t border-bg-border">
                  <div className="flex gap-2">
                    <Input
                      placeholder="Key"
                      value={metadataKeys[0]}
                      onChange={(e) => updateMetadataKey(0, e.target.value)}
                      className="flex-1"
                    />
                    <Input
                      placeholder="Value"
                      value={metadataValues[0]}
                      onChange={(e) => updateMetadataValue(0, e.target.value)}
                      className="flex-1"
                    />
                    <Button type="button" variant="secondary" size="sm" onClick={addMetadataField}>
                      Add
                    </Button>
                  </div>
                  {metadataKeys.slice(1).map((_, index) => (
                    <div key={index} className="flex gap-2">
                      <Input
                        placeholder="Key"
                        value={metadataKeys[index + 1]}
                        onChange={(e) => updateMetadataKey(index + 1, e.target.value)}
                        className="flex-1"
                      />
                      <Input
                        placeholder="Value"
                        value={metadataValues[index + 1]}
                        onChange={(e) => updateMetadataValue(index + 1, e.target.value)}
                        className="flex-1"
                      />
                      {metadataKeys.length > 1 && (
                        <Button
                          variant="ghost"
                          size="sm"
                          type="button"
                          onClick={() => removeMetadataField(index + 1)}
                          className="h-7 w-7 p-0"
                        >
                          <X className="h-4 w-4" />
                        </Button>
                      )}
                    </div>
                  ))}
                </div>
              </details>

              <Button type="submit" variant="primary" fullWidth loading={isPending} disabled={!textContent.trim() || isPending}>
                <FileText className="h-4 w-4" />
                {isPending ? 'Ingesting...' : 'Ingest Text'}
              </Button>
            </div>
          </Card>
        )}

        {/* Error Display */}
        {ingestError && (
          <div className="p-4 bg-danger/10 border border-danger/30 rounded-lg flex items-start gap-3 animate-fade-in" role="alert">
            <AlertCircle className="h-5 w-5 text-danger mt-0.5 flex-shrink-0" />
            <div className="flex-1">
              <p className="text-sm font-medium text-danger">Ingestion Failed</p>
              <p className="text-sm text-fg-muted mt-0.5">{ingestError.message}</p>
            </div>
            <Button variant="ghost" size="sm" onClick={reset}>
              <X className="h-4 w-4" />
            </Button>
          </div>
        )}

        {/* Success Toast */}
        {isSuccess && (
          <div className="fixed bottom-6 right-6 z-50 animate-slide-in-right p-4 bg-success/10 border border-success/30 rounded-xl flex items-center gap-3 shadow-lg">
            <CheckCircle className="h-5 w-5 text-success" />
            <span className="text-sm font-medium text-success">Document ingested successfully!</span>
          </div>
        )}
      </form>
    </div>
  );
};