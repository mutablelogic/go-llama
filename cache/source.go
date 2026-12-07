package cache

import (
	"net/url"
	"path"
	"regexp"
	"strings"

	// Packages
	llama "github.com/mutablelogic/go-llama"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// source is where a model's file is downloaded from, and where it goes in
// the cache
type source struct {
	url     *url.URL // URL of the file
	repo    string   // Repository, such as org/repo, or the host and directory of another URL
	variant string   // Variant, such as a quantization, or empty
	file    string   // Name of the file
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	hostHuggingFace = "huggingface.co"
	branchDefault   = "main"
)

// The quantization in a file's name, such as Q4_K_M, IQ2_XS, F16 or q5_1,
// between separators, before the extension
var reQuant = regexp.MustCompile(`(?i)(?:^|[-_.])((?:I?Q\d+(?:_[A-Z0-9]+)*)|BF16|F16|F32)(?:[-_.][^.]*)?\.[a-z0-9]+$`)

// A part of a path in the cache, which validName checks
var reName = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9._+-]*$`)

// The part number of a split file, such as -00001-of-00003
var reSplit = regexp.MustCompile(`-\d{5}-of-\d{5}$`)

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// parseSource returns where a model's file is from, for these URLs:
//
//   - hf://org/repo[@branch]/path/file
//   - https://huggingface.co/org/repo/resolve/branch/path/file, or /blob/
//   - any other http or https URL of a file
//
// Every part of the model's directory, including a host, must be a valid
// name, so it's always within the cache.
func parseSource(rawurl string) (*source, error) {
	u, err := url.Parse(rawurl)
	if err != nil {
		return nil, llama.ErrInvalidArgument.Withf("url: %v", err)
	}
	var src *source
	switch {
	case u.Scheme == "hf":
		src, err = parseHFScheme(u)
	case (u.Scheme == "https" || u.Scheme == "http") && u.Host == hostHuggingFace:
		src, err = parseHFURL(u)
	case (u.Scheme == "https" || u.Scheme == "http") && u.Host != "":
		src, err = parseHTTPURL(u)
	default:
		return nil, llama.ErrInvalidArgument.Withf("unsupported url: %q", rawurl)
	}
	if err != nil {
		return nil, err
	}
	if !validPath(src.path()) || !validName(src.file) {
		return nil, llama.ErrInvalidArgument.Withf("invalid url: %q", rawurl)
	}
	return src, nil
}

// parseHFScheme parses hf://org/repo[@branch]/path/file
func parseHFScheme(u *url.URL) (*source, error) {
	parts := splitPath(u.Path)
	if u.Host == "" || len(parts) < 2 {
		return nil, llama.ErrInvalidArgument.Withf("expected hf://org/repo/file: %q", u.String())
	}
	repo, branch, _ := strings.Cut(parts[0], "@")
	if branch == "" {
		branch = branchDefault
	}
	return hfSource(u.Host+"/"+repo, branch, parts[1:])
}

// parseHFURL parses https://huggingface.co/org/repo/resolve/branch/path/file,
// or a /blob/ URL, which is the file's web page
func parseHFURL(u *url.URL) (*source, error) {
	parts := splitPath(u.Path)
	if len(parts) < 5 || (parts[2] != "resolve" && parts[2] != "blob") {
		return nil, llama.ErrInvalidArgument.Withf("expected https://huggingface.co/org/repo/resolve/branch/file: %q", u.String())
	}
	return hfSource(parts[0]+"/"+parts[1], parts[3], parts[4:])
}

// hfSource returns the source of a file in a Hugging Face repository
func hfSource(repo, branch string, file []string) (*source, error) {
	for _, part := range append(strings.Split(repo, "/"), branch) {
		if !validName(part) {
			return nil, llama.ErrInvalidArgument.Withf("invalid repository: %q", repo)
		}
	}
	for _, part := range file {
		if !validName(part) {
			return nil, llama.ErrInvalidArgument.Withf("invalid file: %q", strings.Join(file, "/"))
		}
	}
	u := &url.URL{
		Scheme: "https",
		Host:   hostHuggingFace,
		Path:   path.Join("/", repo, "resolve", branch, path.Join(file...)),
	}
	name := file[len(file)-1]
	return &source{url: u, repo: repo, variant: variantOf(name), file: name}, nil
}

// parseHTTPURL parses the URL of a file on any other server: its repository
// is the host and the file's directory
func parseHTTPURL(u *url.URL) (*source, error) {
	parts := splitPath(u.Path)
	if len(parts) == 0 {
		return nil, llama.ErrInvalidArgument.Withf("expected the url of a file: %q", u.String())
	}
	for _, part := range append([]string{u.Hostname()}, parts...) {
		if !validName(part) {
			return nil, llama.ErrInvalidArgument.Withf("invalid url: %q", u.String())
		}
	}
	name := parts[len(parts)-1]
	repo := path.Join(append([]string{u.Hostname()}, parts[:len(parts)-1]...)...)
	return &source{url: u, repo: repo, variant: variantOf(name), file: name}, nil
}

// path returns the directory of the model in the cache: the repository,
// and the file's name without its extension, or the part number of a split
// file, so a repository can hold several models
func (s *source) path() string {
	return path.Join(s.repo, stemOf(s.file))
}

// stemOf returns a file's name without its extension, or the part number of
// a split file, such as -00001-of-00003
func stemOf(name string) string {
	name = strings.TrimSuffix(name, path.Ext(name))
	return reSplit.ReplaceAllString(name, "")
}

// variantOf returns the quantization in a file's name, in upper case, or
// empty when there's none
func variantOf(name string) string {
	if match := reQuant.FindStringSubmatch(name); match != nil {
		return strings.ToUpper(match[1])
	}
	return ""
}

// splitPath returns the parts of a URL's path, without empty ones
func splitPath(p string) []string {
	var parts []string
	for _, part := range strings.Split(p, "/") {
		if part != "" {
			parts = append(parts, part)
		}
	}
	return parts
}

// validPath is whether a slash-separated path can be a model's directory:
// each part is a valid name, and it isn't in the voices' directory, in any
// case, as macOS's filesystem ignores case
func validPath(path string) bool {
	parts := strings.Split(path, "/")
	if strings.EqualFold(parts[0], voicesDir) {
		return false
	}
	for _, part := range parts {
		if !validName(part) {
			return false
		}
	}
	return true
}

// validName is whether a part of a path can be a directory or file in the
// cache: a letter, digit or underscore, then letters, digits, dots,
// underscores, hyphens or plus signs, up to 255 bytes, so it's never hidden,
// a dot, or a flag, and has no separators, spaces or control characters
func validName(part string) bool {
	return len(part) <= 255 && reName.MatchString(part)
}
