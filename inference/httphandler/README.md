# Inference API

Requests of the cache's models, such as speaking text, which are queued as tasks, and the tasks' API.

## Inference

Requests of the cache's models, which run as tasks. Text to speech: text which a text to speech model speaks, in a voice of the model's, or a clone of one of the cache's voices. The audio is a WAV file, which is kept until the task is deleted.

### POST /speak

Queues a task which speaks the text with the model, and returns the task. Name a `voice` of the model's, or a voice to `clone`, not both. Follow the task with `GET /task/{id}`: once it's done, its result is the audio's sample rate, channels and length.

### GET /speak/{id}

Returns the audio of the task, which is done, as a 16-bit PCM WAV file. A task which is queued or running has no audio yet, and nor has a task which failed, or was cancelled.
