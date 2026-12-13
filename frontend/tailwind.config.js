/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        display: ['"Space Grotesk"', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
        sans: ['"DM Sans"', 'sans-serif'],
      },
      colors: {
        bg: {
          DEFAULT: '#0a0a0f',
          elevated: '#111218',
          card: '#16181f',
          border: '#1e2028',
        },
        fg: {
          DEFAULT: '#e8e9ee',
          muted: '#7a7d8a',
          subtle: '#4a4d5a',
        },
        accent: {
          DEFAULT: '#00d4aa',
          dim: '#00d4aa33',
          glow: '#00d4aa44',
        },
        warning: '#f5a623',
        danger: '#ff4757',
      },
      boxShadow: {
        'glow': '0 0 40px -10px #00d4aa44',
        'glow-lg': '0 0 60px -10px #00d4aa66',
        'card': '0 4px 24px -4px rgba(0,0,0,0.5), 0 0 0 1px #1e2028',
        'card-hover': '0 8px 32px -8px rgba(0,0,0,0.6), 0 0 0 1px #00d4aa33',
      },
      backgroundImage: {
        'grid': 'linear-gradient(rgba(0,212,170,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(0,212,170,0.03) 1px, transparent 1px)',
        'radial-glow': 'radial-gradient(ellipse 80% 50% at 50% -20%, rgba(0,212,170,0.15), transparent)',
        'mesh': 'radial-gradient(ellipse at 20% 20%, rgba(0,212,170,0.08) 0%, transparent 50%), radial-gradient(ellipse at 80% 80%, rgba(0,212,170,0.06) 0%, transparent 50%)',
      },
      animation: {
        'fade-in': 'fadeIn 0.5s ease-out forwards',
        'slide-up': 'slideUp 0.6s ease-out forwards',
        'slide-in-right': 'slideInRight 0.4s ease-out forwards',
        'pulse-glow': 'pulseGlow 3s ease-in-out infinite',
        'float': 'float 6s ease-in-out infinite',
        'shimmer': 'shimmer 2s linear infinite',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        slideUp: {
          '0%': { opacity: '0', transform: 'translateY(20px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        slideInRight: {
          '0%': { opacity: '0', transform: 'translateX(20px)' },
          '100%': { opacity: '1', transform: 'translateX(0)' },
        },
        pulseGlow: {
          '0%, 100%': { boxShadow: '0 0 20px -5px #00d4aa44' },
          '50%': { boxShadow: '0 0 40px -5px #00d4aa88' },
        },
        float: {
          '0%, 100%': { transform: 'translateY(0)' },
          '50%': { transform: 'translateY(-10px)' },
        },
        shimmer: {
          '0%': { backgroundPosition: '-200% 0' },
          '100%': { backgroundPosition: '200% 0' },
        },
      },
    },
  },
  plugins: [],
}