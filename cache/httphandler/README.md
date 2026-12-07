# Cache API

The cache's models and voices.

## Models

Models in the cache, and common models which can be downloaded. A model's path is its directory in the cache, such as `ggerganov/whisper.cpp/ggml-tiny-q5_1`. In a URL path it's one segment, with each `/` escaped as `%2F`.

### GET /model

Lists the models, sorted by path: those in the cache, and the common models which aren't. Filter by `status` (`available`, `cached` or `loaded`), `family`, `engine`, `capability` or `repo`, and page with `offset` and `limit`. `count` is how many match.

### POST /model

Downloads a model into the cache, by `name`: a common model's path, or a URL of a file (`hf://org/repo/file`, a Hugging Face URL, or any other http or https URL). A common model downloads all its files, such as its mmproj. Files already in the cache aren't downloaded again.

With `load`, the model is also loaded into memory by its engine. It's unloaded once it's been idle for longer than `keep_alive`, such as `5m`, or never when that's empty.

When the `Accept` header names `text/event-stream`, the download's progress streams as `progress` events, then a `result` event with the model, or an `error` event.

### GET /model/{path}

Returns the model: in the cache, loaded, or a common model which is available to download.

### DELETE /model/{path}

Deletes the model's files from the cache, and returns it as it was. A loaded model can't be deleted; unload it first.

### POST /model/{path}/unload

Unloads the model from memory. It stays in the cache. A model a task is using isn't unloaded.

## Voices

Clips of people speaking, which text to speech models clone. Each has a name, which is an identifier.

### GET /voice

Lists the voices, sorted by name. Filter by `language`, and page with `offset` and `limit`.

### POST /voice

Creates a voice from a form: its `name`, the clip as `file` (WAV, MP3 or FLAC, 3 to 30 seconds), and optionally a `description`, the clip's `transcript` and its `language`.

### GET /voice/{name}

Returns the voice: its clip's format, sample rate and duration, and what's known of it.

### PATCH /voice/{name}

Replaces the voice's description, transcript and language.

### DELETE /voice/{name}

Deletes the voice, and returns it as it was. A voice a task is using isn't deleted.
