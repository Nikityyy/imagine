import {
  Heart,
  Image as ImageIcon,
  Search,
} from 'lucide-react'
import {
  startTransition,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react'
import type { FormEvent } from 'react'
import './App.css'

type ImageItem = {
  id: string
  prompt: string
  source_prompt: string
  aspect_ratio: number
  tile_span: number
  created_at: number
  url: string
  liked: boolean
  persistent: boolean
}

type HealthState = {
  status: string
  model: string
  mode: 'diffusers' | 'procedural'
  loading: boolean
  last_error: string
}

const skeletonRatios = [0.78, 0.92, 1.08, 1.24]
const MAX_RENDERED_IMAGES = 48

function App() {
  const [promptInput, setPromptInput] = useState('')
  const [activePrompt, setActivePrompt] = useState('')
  const [images, setImages] = useState<ImageItem[]>([])
  const [likedImages, setLikedImages] = useState<ImageItem[]>([])
  const [isLoading, setIsLoading] = useState(false)
  const [hasBooted, setHasBooted] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState<HealthState | null>(null)
  const [feedCycle, setFeedCycle] = useState(0)
  const sentinelRef = useRef<HTMLDivElement | null>(null)
  const lastLoadCycleRef = useRef(-1)
  const deferredPrompt = useDeferredValue(activePrompt)

  const likedLookup = useMemo(
    () => new Set(likedImages.map((item) => item.id)),
    [likedImages],
  )

  async function loadHealth() {
    const response = await fetch('/api/health')
    if (!response.ok) return
    const data = (await response.json()) as HealthState
    setHealth(data)
  }

  async function loadLiked() {
    const response = await fetch('/api/liked')
    if (!response.ok) return
    const data = (await response.json()) as { items: ImageItem[] }
    setLikedImages(data.items)
  }

  async function loadFeed(nextPrompt = activePrompt, replace = false) {
    if (isLoading) return
    setIsLoading(true)
    setError('')

    try {
      const params = new URLSearchParams({
        limit: '1',
      })
      if (nextPrompt) {
        params.set('prompt', nextPrompt)
      }

      const response = await fetch(`/api/feed?${params.toString()}`)
      if (!response.ok) {
        throw new Error('Image generation request failed')
      }

      const data = (await response.json()) as { items: ImageItem[] }
      await loadHealth()
      startTransition(() => {
        setImages((current) => {
          const merged = data.items.map((item) => ({
            ...item,
            liked: item.liked || likedLookup.has(item.id),
          }))
          const next = replace ? merged : [...current, ...merged]
          return next.slice(-MAX_RENDERED_IMAGES)
        })
      })
      setFeedCycle((value) => value + 1)
    } catch (fetchError) {
      setError(
        fetchError instanceof Error ? fetchError.message : 'Unable to load feed',
      )
    } finally {
      setIsLoading(false)
      setHasBooted(true)
    }
  }

  useEffect(() => {
    void loadHealth()
    void loadLiked()
  }, [])

  useEffect(() => {
    if (!health?.loading) return
    const timer = window.setInterval(() => {
      void loadHealth()
    }, 2500)
    return () => window.clearInterval(timer)
  }, [health?.loading])

  useEffect(() => {
    if (!hasBooted) {
      void loadFeed('', true)
    }
  }, [hasBooted])

  useEffect(() => {
    const node = sentinelRef.current
    if (!node) return

    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0]
        if (!entry?.isIntersecting || isLoading) return
        if (lastLoadCycleRef.current === feedCycle) return
        lastLoadCycleRef.current = feedCycle
        void loadFeed()
      },
      { rootMargin: '120px 0px 120px 0px', threshold: 0.2 },
    )

    observer.observe(node)
    return () => observer.disconnect()
  }, [feedCycle, isLoading, activePrompt, likedLookup])

  async function toggleLike(item: ImageItem) {
    const response = await fetch(`/api/images/${item.id}/like`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ liked: !item.liked }),
    })
    if (!response.ok) return

    const data = (await response.json()) as { item: ImageItem }
    const updated = data.item

    setImages((current) =>
      current.map((entry) =>
        entry.id === item.id
          ? {
            ...entry,
            liked: updated.liked,
            persistent: updated.persistent,
            url: updated.url || entry.url,
          }
          : entry,
      ),
    )

    setLikedImages((current) => {
      if (updated.liked) {
        return [updated, ...current.filter((entry) => entry.id !== updated.id)]
      }
      return current.filter((entry) => entry.id !== item.id)
    })
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const nextPrompt = promptInput.trim()
    lastLoadCycleRef.current = -1
    setActivePrompt(nextPrompt)
    setImages([])
    void loadFeed(nextPrompt, true)
  }

  function clearPrompt() {
    lastLoadCycleRef.current = -1
    setPromptInput('')
    setActivePrompt('')
    setImages([])
    void loadFeed('', true)
  }

  const displayImages = images.map((item) => ({
    ...item,
    liked: item.liked || likedLookup.has(item.id),
  }))

  const healthLabel = health?.loading
    ? 'Loading model'
    : health?.mode === 'procedural'
      ? 'Fallback mode'
      : 'Local model ready'

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <nav className="sidebar-nav">
          <div className="sidebar-nav-item sidebar-nav-item-active" onClick={() => window.location.reload()}>
            <ImageIcon size={15} strokeWidth={1.8} />
            <span>Imagine</span>
          </div>
        </nav>

        <section className="sidebar-section">
          <div className="sidebar-label">Saved</div>
          <div className="saved-list">
            {likedImages.slice(0, 10).map((item) => (
              <button
                key={item.id}
                type="button"
                className="saved-row"
                onClick={() => {
                  const nextPrompt =
                    item.source_prompt === 'discover'
                      ? item.prompt
                      : item.source_prompt
                  setPromptInput(nextPrompt)
                  setActivePrompt(nextPrompt)
                  setImages([])
                  lastLoadCycleRef.current = -1
                  void loadFeed(nextPrompt, true)
                }}
              >
                <Heart size={12} strokeWidth={1.8} />
                <span>{item.prompt}</span>
              </button>
            ))}
          </div>
        </section>
      </aside>

      <main className="main">
        <header className="main-header">
          <div className="header-left">
            <h1>{deferredPrompt ? 'Results' : 'Discover'}</h1>
            {deferredPrompt ? (
              <button type="button" className="prompt-chip" onClick={clearPrompt}>
                {deferredPrompt}
              </button>
            ) : null}
          </div>
          <div className="header-right">{healthLabel}</div>
        </header>

        {health?.last_error ? (
          <div className="status-banner">{health.last_error}</div>
        ) : null}
        {error ? <div className="status-banner">{error}</div> : null}

        <section className="feed-grid">
          {displayImages.map((item) => (
            <article
              key={item.id}
              className="image-card"
              style={{ ['--ratio' as string]: item.aspect_ratio }}
            >
              <img src={item.url} alt={item.prompt} loading="lazy" decoding="async" />
              <button
                className={`image-like ${item.liked ? 'image-like-active' : ''}`}
                type="button"
                onClick={() => void toggleLike(item)}
              >
                <Heart size={14} strokeWidth={1.8} />
              </button>
            </article>
          ))}

          {!hasBooted || isLoading
            ? Array.from({ length: 1 }).map((_, index) => (
              <div
                key={`skeleton-${index}`}
                className="image-card image-card-skeleton"
                style={{
                  ['--ratio' as string]:
                    skeletonRatios[index % skeletonRatios.length],
                }}
              />
            ))
            : null}
        </section>

        <div ref={sentinelRef} className="feed-sentinel" />

        <form className="composer" onSubmit={handleSubmit}>
          <div className="composer-shell">
            <Search size={15} strokeWidth={1.8} className="composer-icon" />
            <input
              type="text"
              value={promptInput}
              onChange={(event) => setPromptInput(event.target.value)}
              placeholder="Type to imagine"
              aria-label="Type to imagine"
            />
            {activePrompt ? (
              <button type="button" className="composer-secondary" onClick={clearPrompt}>
                Clear
              </button>
            ) : null}
            <button type="submit" className="composer-primary" disabled={isLoading}>
              {isLoading ? '...' : 'Generate'}
            </button>
          </div>
        </form>
      </main>
    </div>
  )
}

export default App
