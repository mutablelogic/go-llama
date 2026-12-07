package cache

import (
	"context"
	"sync"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// locks are locks on models' paths, so a model is downloaded once at a time
type locks struct {
	mu    sync.Mutex
	paths map[string]*pathLock
}

// pathLock is held when its channel is full, and is shared by those who
// hold it or wait for it
type pathLock struct {
	ch   chan struct{}
	refs int
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// lock waits for the lock on the path, and returns the function which
// releases it. Returns the context's error when it's done first.
func (l *locks) lock(ctx context.Context, path string) (func(), error) {
	l.mu.Lock()
	if l.paths == nil {
		l.paths = make(map[string]*pathLock)
	}
	p, exists := l.paths[path]
	if !exists {
		p = &pathLock{ch: make(chan struct{}, 1)}
		l.paths[path] = p
	}
	p.refs++
	l.mu.Unlock()

	select {
	case p.ch <- struct{}{}:
		return func() {
			<-p.ch
			l.release(path, p)
		}, nil
	case <-ctx.Done():
		l.release(path, p)
		return nil, ctx.Err()
	}
}

// release forgets the path's lock when no one holds it or waits for it
func (l *locks) release(path string, p *pathLock) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if p.refs--; p.refs == 0 {
		delete(l.paths, path)
	}
}

// tryLock takes the lock on the path, when no one holds it or waits for it,
// and returns the function which releases it, or returns false
func (l *locks) tryLock(path string) (func(), bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if _, exists := l.paths[path]; exists {
		return nil, false
	}
	if l.paths == nil {
		l.paths = make(map[string]*pathLock)
	}
	p := &pathLock{ch: make(chan struct{}, 1), refs: 1}
	p.ch <- struct{}{}
	l.paths[path] = p
	return func() {
		<-p.ch
		l.release(path, p)
	}, true
}
