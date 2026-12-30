# airharp

Uma harpa de ar tocada pela webcam. Faça uma pinça com as duas mãos para esticar uma corda no ar, solte para ela ficar lá e passe o dedo por ela para tocar.

## Como funciona

1. **Rastreamento:** o [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) acha 21 pontos por mão, cerca de 11 ms por quadro.
2. **Criar corda:** faça a pinça com as duas mãos e afaste. Quando soltar, ela fica parada no ar. Com o modo de uma mão (tecla `o`), só a mão direita cria: faça a pinça e arraste, enquanto a esquerda só toca. A corda já toca enquanto você estica, e a nota acompanha o tamanho.
3. **Nota:** o comprimento da corda escolhe a nota, e corda mais longa soa mais grave. São 24 notas de uma escala de 5 notas (C, D, Eb, G, Ab), a partir de C2.
4. **Tocar:** a corda toca quando a ponta de um dedo atravessa ela. A velocidade do dedo define o volume e o brilho do som.
   **Apagar:** ligue a borracha com a tecla `e`, feche a mão e passe o punho sobre a corda. Ela some soltando faíscas.
5. **Som:** não usa samples. Cada nota é sintetizada em numpy e tocada ao vivo com `sounddevice`. A tecla `s` troca o timbre: harpa com [Karplus-Strong](https://en.wikipedia.org/wiki/Karplus%E2%80%93Strong_string_synthesis) (1983), teclado e sino com [síntese FM](https://en.wikipedia.org/wiki/Frequency_modulation_synthesis) (o teclado no estilo do piano elétrico do Yamaha DX7) e marimba com síntese modal, uma soma de senoides nas frequências da lâmina.
6. **Gráficos:** OpenCV desenha as cordas com brilho e o nome da nota em cima de cada uma (também na que você está esticando), a vibração depois de cada toque, as faíscas e o painel de rastreamento.

## Requisitos

- Python 3.12+ e [uv](https://docs.astral.sh/uv/)
- Uma webcam
- PortAudio, para o áudio:

```bash
sudo apt install libportaudio2
```

## Rodando

```bash
uv sync
uv run main.py
```

Na primeira execução, o modelo `hand_landmarker.task` (cerca de 8 MB) é baixado para `models/`.

| Gesto | Ação |
|-------|------|
| pinça com as duas mãos, afastar e soltar | cria uma corda |
| no modo de uma mão: pinça com a direita, arrastar e soltar | cria uma corda (a esquerda já pode tocar nela) |
| ponta do dedo atravessando a corda | toca |
| punho fechado sobre a corda, com a borracha ligada | apaga aquela corda |

| Tecla | Ação |
|-------|------|
| `e` | liga ou desliga a borracha |
| `s` | troca o timbre: harpa, teclado, sino, marimba |
| `o` | liga ou desliga o modo de uma mão: só a mão de criar (`BUILDER_HAND`, direita por padrão) faz cordas |
| `c` | apaga todas as cordas |
| `h` | mostra ou esconde o esqueleto das mãos |
| `p` | mostra ou esconde o painel de log |
| `m` | mostra ou esconde o menu de teclas |
| `t` | abre a caixa para escrever um pedido ao agente (com o agente ligado) |
| `a` | pede ao agente para continuar o que você tocou (com o agente ligado) |
| `q` / `Esc` | sai |

## Configuração

Todos os valores ficam em [`airharp/config/settings.py`](airharp/config/settings.py) e são validados pelo pydantic. Para mudar qualquer um, use variáveis de ambiente com o prefixo `AIRHARP_` e `__` entre o grupo e o campo, ou um arquivo `.env` na raiz:

```bash
AIRHARP_CAMERA__INDEX=1 AIRHARP_SYNTH__DECAY=0.998 uv run main.py
```

O [`.env.example`](.env.example) lista todas as variáveis com os valores padrão:

```bash
cp .env.example .env
```

| Grupo | Exemplos |
|-------|----------|
| `CAMERA` | `INDEX`, `WIDTH`, `HEIGHT`, `MIRROR` |
| `TRACKING` | `DETECTION_CONFIDENCE`, `TRACKING_CONFIDENCE` |
| `HARP` | `SCALE`, `NOTE_COUNT`, `BASE_FREQUENCY`, `PINCH_START`, `PINCH_RELEASE`, `RELEASE_DELAY`, `BUILDER_HAND`, `MIN_SPEED`, `FULL_SPEED`, `ERASER_RADIUS` |
| `SYNTH` | `SAMPLE_RATE`, `DECAY`, `MAX_SECONDS`, `BLOCK_SIZE` |
| `PARTICLES` | `PER_PLUCK`, `IDLE_RATE`, `GRAVITY`, `LIFETIME`, `CAPACITY` |
| `DISPLAY` | `SHOW_HANDS`, `SHOW_PANEL`, `SHOW_MENU` |
| `COMPOSER` | `MODEL`, `BASE_URL`, `API_KEY`, `REASONING_EFFORT`, `MAX_TOKENS`, `RECENT_NOTES`, `MAX_PHRASE_NOTES` |

## Agente de composição

Um agente feito com [Pydantic AI](https://ai.pydantic.dev/) ajuda a compor na escala da harpa. Ele funciona com qualquer API compatível com OpenAI: a própria OpenAI, ou um servidor local como Ollama ou LM Studio. Fica desligado até você escolher um modelo no `.env`:

```bash
# OpenAI
AIRHARP_COMPOSER__MODEL=gpt-4.1-mini
AIRHARP_COMPOSER__API_KEY=sk-...

# ou qualquer outro servidor compatível, como o Groq
AIRHARP_COMPOSER__MODEL=openai/gpt-oss-120b
AIRHARP_COMPOSER__BASE_URL=https://api.groq.com/openai/v1
AIRHARP_COMPOSER__API_KEY=...

# ou Ollama, local e sem chave
AIRHARP_COMPOSER__MODEL=llama3.1
AIRHARP_COMPOSER__BASE_URL=http://localhost:11434/v1
```

`REASONING_EFFORT` e `MAX_TOKENS` são opcionais e só são enviados quando definidos, porque nem todo servidor aceita: o primeiro faz modelos que raciocinam pensarem menos ou mais, o segundo dá espaço para o raciocínio ou mantém o pedido dentro dos limites do provedor.

Com o agente ligado:

- **Aperte `t`** e escreva o pedido na caixa que aparece na janela, depois Enter para enviar (Esc fecha): "cria uma melodia triste e toca", "toca uma frase que suba devagar".
- **Aperte `a`** na janela para ele ouvir o que você acabou de tocar e responder com uma frase.
- A resposta aparece na janela, acima do menu, e a tecla `a` acende enquanto o agente pensa.
- Quando você pede para criar algo, ele monta as cordas das notas e toca, para você repetir depois.

O agente tem quatro ferramentas: ler as notas que você tocou, ver as cordas na tela, tocar uma frase pelo sintetizador e criar cordas no tamanho certo para cada nota. Ele lembra da conversa enquanto o app está aberto.

## Estrutura

```
main.py                       ponto de entrada e loop principal
airharp/
  config/settings.py          configuração (pydantic-settings)
  composer/
    phrase.py                 modelos de nota, frase e layout de cordas
    studio.py                 estado compartilhado entre o agente e o loop principal
    agent.py                  agente Pydantic AI e suas ferramentas
    talk.py                   caixa de texto da tecla t
    worker.py                 thread do agente e respostas para a janela
  tracking/hands.py           detecção das mãos e modelo Hand
  instrument/
    scale.py                  escala e comprimento → nota
    geometry.py               cruzamento de segmentos
    harp.py                   cordas, pinça, toques e borracha
  sound/
    synth.py                  timbres: harpa, teclado, sino e marimba
    mixer.py                  saída de áudio com várias vozes
  graphics/
    strings.py                cordas com brilho, vibração e nome da nota
    particles.py              sistema de faíscas
    overlay.py                esqueleto da mão, anel da borracha e painel
    scene.py                  monta o quadro final com bloom
scripts/naruto.py             toca a música triste do Naruto sem câmera
tests/                        testes sem câmera nem placa de som
```

## Scripts

`scripts/naruto.py` toca a música triste do Naruto no sintetizador da harpa, sem câmera. Opcionalmente, escolha o timbre:

```bash
uv run python -m scripts.naruto          # harpa
uv run python -m scripts.naruto keys     # teclado, sino (bell) ou marimba
```

## Desenvolvimento

```bash
uv run ruff format .
uv run ruff check .
uv run pytest
```
