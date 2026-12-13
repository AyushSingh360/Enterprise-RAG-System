import { useState, useCallback } from 'react';
import { 
  LayoutDashboard, 
  Upload, 
  Search, 
  FileText, 
  Settings,
  ChevronLeft,
  ChevronRight,
  X,
  Menu,
  Sparkles,
} from 'lucide-react';
import { Button } from './components/ui/Button';
import { Card } from './components/ui/Card';
import { Badge } from './components/ui/Badge';
import { Input, Label } from './components/ui/Input';
import { QueryInterface } from './components/QueryInterface';
import { DocumentList } from './components/DocumentList';
import { IngestionForm } from './components/IngestionForm';
import { cn } from './lib/utils';

type Tab = 'query' | 'ingest' | 'documents' | 'settings';

const tabs: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: 'query', label: 'Query', icon: <Search className="h-5 w-5" /> },
  { id: 'ingest', label: 'Ingest', icon: <Upload className="h-5 w-5" /> },
  { id: 'documents', label: 'Documents', icon: <FileText className="h-5 w-5" /> },
  { id: 'settings', label: 'Settings', icon: <Settings className="h-5 w-5" /> },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>('query');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [queryCount, setQueryCount] = useState(0);

  const handleQuery = useCallback(() => {
    setQueryCount(c => c + 1);
  }, []);

  return (
    <div className="min-h-screen bg-bg flex">
      {/* Mobile Sidebar Overlay */}
      {mobileSidebarOpen && (
        <div 
          className="fixed inset-0 z-40 bg-black/50 backdrop-blur-sm lg:hidden"
          onClick={() => setMobileSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar */}
      <aside 
        className={cn(
          'fixed lg:static inset-y-0 left-0 z-50 w-64 bg-bg-card border-r border-bg-border',
          'flex flex-col transition-transform duration-300 ease-in-out',
          'lg:translate-x-0',
          mobileSidebarOpen ? 'translate-x-0' : '-translate-x-full',
          !sidebarOpen && 'lg:w-16'
        )}
        aria-label="Main navigation"
      >
        {/* Header */}
        <div className={cn('flex items-center justify-between h-16 px-4 border-b border-bg-border', !sidebarOpen && 'lg:justify-center')}>
          <div className={cn('flex items-center gap-3', !sidebarOpen && 'lg:gap-0')}>
            <div className="p-2 bg-accent/10 rounded-lg">
              <Sparkles className="h-5 w-5 text-accent" />
            </div>
            {sidebarOpen && (
              <span className="font-display font-semibold text-lg text-fg">RAG Pipeline</span>
            )}
          </div>
          {!sidebarOpen && (
            <Button 
              variant="ghost" 
              size="sm" 
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden"
              aria-label="Expand sidebar"
            >
              <ChevronRight className="h-4 w-4" />
            </Button>
          )}
        </div>

        {/* Navigation */}
        <nav className="flex-1 px-3 py-4 space-y-1" aria-label="Main">
          {tabs.map(tab => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={cn(
                'w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all',
                'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-bg',
                activeTab === tab.id
                  ? 'bg-accent/10 text-accent border-l-2 border-accent'
                  : 'text-fg-muted hover:text-fg hover:bg-bg-elevated',
                !sidebarOpen && 'lg:justify-center lg:px-2'
              )}
              aria-current={activeTab === tab.id ? 'page' : undefined}
            >
              <span className="flex-shrink-0">{tab.icon}</span>
              {sidebarOpen && <span>{tab.label}</span>}
            </button>
          ))}
        </nav>

        {/* Footer */}
        <div className={cn('p-3 border-t border-bg-border', !sidebarOpen && 'lg:hidden')}>
          {sidebarOpen && (
            <div className="flex items-center gap-3 p-2 bg-bg-elevated rounded-lg">
              <div className="p-1.5 bg-accent/10 rounded">
                <Sparkles className="h-4 w-4 text-accent" />
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-xs font-medium text-fg">Enterprise RAG System</p>
                <p className="text-xs text-fg-subtle">v1.0.0</p>
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <main className={cn('flex-1 flex flex-col min-w-0', sidebarOpen ? 'lg:ml-64' : 'lg:ml-16')}>
        {/* Top Bar */}
        <header className="h-16 bg-bg-card/80 backdrop-blur-xl border-b border-bg-border sticky top-0 z-30">
          <div className="h-full px-4 lg:px-6 flex items-center justify-between">
            <div className="flex items-center gap-4">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setMobileSidebarOpen(true)}
                className="lg:hidden"
                aria-label="Open menu"
              >
                <Menu className="h-5 w-5" />
              </Button>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setSidebarOpen(!sidebarOpen)}
                className="hidden lg:flex"
                aria-label={sidebarOpen ? 'Collapse sidebar' : 'Expand sidebar'}
              >
                {sidebarOpen ? <ChevronLeft className="h-5 w-5" /> : <ChevronRight className="h-5 w-5" />}
              </Button>
              {sidebarOpen && (
                <h1 className="font-display font-semibold text-lg text-fg">
                  {tabs.find(t => t.id === activeTab)?.label}
                </h1>
              )}
            </div>
            <div className="flex items-center gap-3">
              <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 bg-bg-elevated rounded-lg">
                <Badge variant="info" size="sm" dot>
                  {queryCount} queries
                </Badge>
              </div>
              <div className="w-8 h-8 rounded-full bg-gradient-to-br from-accent to-blue-500 flex items-center justify-center">
                <span className="text-xs font-bold text-bg">RP</span>
              </div>
            </div>
          </div>
        </header>

        {/* Page Content */}
        <div className="flex-1 p-4 lg:p-6 overflow-auto">
          <div className="max-w-6xl mx-auto w-full">
            {activeTab === 'query' && (
              <QueryInterface onQuery={handleQuery} />
            )}
            {activeTab === 'ingest' && (
              <IngestionForm onSuccess={handleQuery} />
            )}
            {activeTab === 'documents' && (
              <DocumentList onRefresh={() => setQueryCount(c => c + 1)} />
            )}
            {activeTab === 'settings' && (
              <SettingsPage />
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

const SettingsPage = () => (
  <div className="space-y-6 animate-fade-in">
    <div>
      <h1 className="font-display font-semibold text-2xl text-fg mb-1">Settings</h1>
      <p className="text-fg-muted">Configure your RAG Pipeline instance</p>
    </div>

    <Card className="p-6" variant="elevated">
      <h2 className="font-medium text-fg mb-4">API Configuration</h2>
      <div className="space-y-4">
        <div>
          <Label>API Base URL</Label>
          <Input
            value="http://localhost:8000"
            disabled
            className="bg-bg-elevated"
          />
        </div>
        <div>
          <Label>Request Timeout</Label>
          <Input
            type="number"
            value={120000}
            disabled
            className="bg-bg-elevated"
          />
        </div>
      </div>
    </Card>

    <Card className="p-6" variant="elevated">
      <h2 className="font-medium text-fg mb-4">Retrieval Settings</h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <Label>Default Top K</Label>
          <Input type="number" value={5} disabled className="bg-bg-elevated" />
        </div>
        <div>
          <Label>Similarity Threshold</Label>
          <Input type="number" value={0.7} step={0.05} disabled className="bg-bg-elevated" />
        </div>
        <div>
          <Label>Default LLM Model</Label>
          <Input value="gpt-4-turbo-preview" disabled className="bg-bg-elevated" />
        </div>
        <div>
          <Label>Temperature</Label>
          <Input type="number" value={0} step={0.1} disabled className="bg-bg-elevated" />
        </div>
      </div>
    </Card>

    <Card className="p-6" variant="elevated">
      <h2 className="font-medium text-fg mb-4">Chunking Configuration</h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <Label>Chunk Size (tokens)</Label>
          <Input type="number" value={512} disabled className="bg-bg-elevated" />
        </div>
        <div>
          <Label>Chunk Overlap (tokens)</Label>
          <Input type="number" value={50} disabled className="bg-bg-elevated" />
        </div>
      </div>
    </Card>

    <Card className="p-6" variant="bordered">
      <h2 className="font-medium text-fg mb-4">About</h2>
      <div className="space-y-2 text-sm text-fg-muted">
        <p>RAG Pipeline - Enterprise Retrieval-Augmented Generation System</p>
        <p>Version 1.0.0</p>
        <p>Built with FastAPI, React, TypeScript, and Tailwind CSS</p>
      </div>
    </Card>
  </div>
);