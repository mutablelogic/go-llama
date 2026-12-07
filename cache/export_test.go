package cache

// Source is what parseSource returns, for the tests
type Source struct {
	URL, Repo, Variant, File, Path string
}

// ParseSource parses a model's URL, for the tests
func ParseSource(url string) (*Source, error) {
	src, err := parseSource(url)
	if err != nil {
		return nil, err
	}
	return &Source{URL: src.url.String(), Repo: src.repo, Variant: src.variant, File: src.file, Path: src.path()}, nil
}

// CommonModels returns the common models, for the tests
var CommonModels = commonModels
