# Fork notice

This is the networkinss fork of [liminalpurple/llama-go](https://github.com/liminalpurple/llama-go)
(formerly `tcpipuk/llama-go`, itself a fork of `go-skynet/go-llama.cpp`). It exists so that
`github.com/networkinss/gollum` can pin a commit that does not vanish on an upstream history rewrite.

The only change against upstream is the module path, `github.com/networkinss/llama-go`, in
`go.mod` and the Go imports. README and docs are left as upstream wrote them, so they still
say `liminalpurple`.

Syncing from upstream: merge `liminalpurple/llama-go` `main`, then re-run the module-path
replacement on `go.mod` and `*.go` if upstream added new imports.
