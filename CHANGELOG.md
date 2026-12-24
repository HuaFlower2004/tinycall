# Changelog

## 0.1.0

First release.

- `tinycall data` lets a teacher write training sentences for the functions in a Python file, and
  checks every one of them. The teacher is any OpenAI-compatible endpoint, Claude Code, a local
  model, or plain templates.
- `tinycall train` fine-tunes Qwen3-0.6B on them.
- `tinycall run`, `tinycall serve` and `tinycall.load` turn requests into calls. The answer is always
  a valid call, and text is always copied from the request.
- `tinycall eval` counts what is right on sentences the model has not seen.
- `tinycall export` saves an ordinary model for other programs.
- Three sets of functions with 2,000 sentences each, and 1,161 test requests.
- The trained model of the smart home is attached to the release, to try tinycall without training.
