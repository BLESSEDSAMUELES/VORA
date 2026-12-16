import React from 'react'

export class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    console.error('VORA UI error:', error, info?.componentStack)
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <div className="grid min-h-full place-items-center p-6">
        <div className="panel max-w-lg p-6">
          <h1 className="text-lg font-semibold">The page hit an error</h1>
          <p className="mt-2 text-sm text-slate">Your data on the server is safe. Reload the page to continue.</p>
          <pre className="mt-4 max-h-40 overflow-auto rounded-md bg-fog p-3 text-xs whitespace-pre-wrap">{String(this.state.error)}</pre>
          <button className="btn btn-primary mt-5" onClick={() => window.location.reload()}>Reload</button>
        </div>
      </div>
    )
  }
}
