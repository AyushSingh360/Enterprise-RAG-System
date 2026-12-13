import { forwardRef } from 'react';
import { cn } from '../../lib/utils';

interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: 'default' | 'success' | 'warning' | 'danger' | 'info' | 'outline';
  size?: 'sm' | 'md' | 'lg';
  dot?: boolean;
}

export const Badge = forwardRef<HTMLSpanElement, BadgeProps>(
  ({ 
    className, 
    variant = 'default', 
    size = 'md', 
    dot = false,
    children,
    ...props 
  }, ref) => {
    const variants = {
      default: 'bg-bg-elevated text-fg-muted border border-bg-border',
      success: 'bg-accent/10 text-accent border-accent/20',
      warning: 'bg-warning/10 text-warning border-warning/20',
      danger: 'bg-danger/10 text-danger border-danger/20',
      info: 'bg-blue-500/10 text-blue-400 border-blue-400/20',
      outline: 'bg-transparent text-fg border-bg-border',
    };

    const sizes = {
      sm: 'px-2 py-0.5 text-xs gap-1',
      md: 'px-2.5 py-1 text-sm gap-1.5',
      lg: 'px-3 py-1.5 text-base gap-2',
    };

    return (
      <span
        ref={ref}
        className={cn(
          'inline-flex items-center font-medium rounded-full border',
          variants[variant],
          sizes[size],
          className
        )}
        {...props}
      >
        {dot && (
          <span className={cn(
            'h-1.5 w-1.5 rounded-full',
            variant === 'success' && 'bg-accent',
            variant === 'warning' && 'bg-warning',
            variant === 'danger' && 'bg-danger',
            variant === 'info' && 'bg-blue-400',
            variant === 'default' && 'bg-fg-subtle',
            variant === 'outline' && 'bg-fg-muted',
          )} />
        )}
        {children}
      </span>
    );
  }
);

Badge.displayName = 'Badge';

interface StatusIndicatorProps {
  status: 'healthy' | 'degraded' | 'unhealthy' | 'unknown';
  label?: string;
  size?: 'sm' | 'md' | 'lg';
}

export const StatusIndicator = ({ status, label, size = 'md' }: StatusIndicatorProps) => {
  const configs = {
    healthy: { variant: 'success' as const, dot: true, text: 'Healthy' },
    degraded: { variant: 'warning' as const, dot: true, text: 'Degraded' },
    unhealthy: { variant: 'danger' as const, dot: true, text: 'Unhealthy' },
    unknown: { variant: 'default' as const, dot: true, text: 'Unknown' },
  };

  const config = configs[status];
  const sizes = { sm: 'text-xs', md: 'text-sm', lg: 'text-base' };

  return (
    <span className="inline-flex items-center gap-1.5">
      <Badge variant={config.variant} size={size} dot>
        {label || config.text}
      </Badge>
    </span>
  );
};