# Whisper reference audio

The four speech clips contain locally synthesized test sentences. Each release WAV holds mono, 16 kHz, 16-bit signed PCM. Regenerating the samples with FFmpeg 6.1.1, Flite 2.2 and eSpeak NG 1.51 reproduces the PCM byte for byte. WAV metadata can vary between FFmpeg builds.

| File | Synthesizer | Text |
| --- | --- | --- |
| `speech-0.wav` | Flite, `slt` voice | The local model service accepts ordinary text images and audio. |
| `speech-1.wav` | Flite, `slt` voice | Please turn left at the next street. The meeting starts at three. |
| `speech-fr.wav` | eSpeak NG, `fr` voice, 145 words per minute | Le service local traite le texte, les images et le son. |
| `speech-es.wav` | eSpeak NG, `es` voice, 145 words per minute | El sistema procesa texto, imágenes y sonido en esta computadora. |
| `silence.wav` | Digital silence | 32,000 zero samples, two seconds. |

Use these commands in a fresh directory to reproduce the samples.

```sh
ffmpeg -f lavfi -i 'flite=voice=slt:text=The local model service accepts ordinary text images and audio.' -ac 1 -ar 16000 -c:a pcm_s16le speech-0.wav
ffmpeg -f lavfi -i 'flite=voice=slt:text=Please turn left at the next street. The meeting starts at three.' -ac 1 -ar 16000 -c:a pcm_s16le speech-1.wav
espeak-ng -v fr -s 145 -w fr-source.wav 'Le service local traite le texte, les images et le son.'
espeak-ng -v es -s 145 -w es-source.wav 'El sistema procesa texto, imágenes y sonido en esta computadora.'
ffmpeg -i fr-source.wav -ac 1 -ar 16000 -c:a pcm_s16le speech-fr.wav
ffmpeg -i es-source.wav -ac 1 -ar 16000 -c:a pcm_s16le speech-es.wav
ffmpeg -f lavfi -i anullsrc=r=16000:cl=mono -t 2 -c:a pcm_s16le silence.wav
```

The [case manifest](whisper-cases.json) identifies the language, timestamp mode and transcript used by each reference check.
