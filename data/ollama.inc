; talking to a model server, see ollama.asm. a program opens one connection, and every
; thread that asks something has a request of its own
extern ollama_open, ollama_close, ollama_alive, ollama_new, ollama_free
extern ollama_body, ollama_chat, ollama_read, ollama_cancel, ollama_post, ollama_ctx

; the connection
OC_SESSION equ 0
OC_CONN    equ 8
OC_API     equ 16               ; one of these
OC_SIZE    equ 24
API_OLLAMA equ 0                ; /api/chat
API_OPENAI equ 1                ; /v1/chat/completions, for vllm and the like

; a request. this part is the caller's, whatever is 0 is left to the server
OL_MODEL   equ 0                ; its name
OL_MSGS    equ 8                ; the messages, OM_SIZE each
OL_NMSG    equ 16
OL_TEMP    equ 24               ; text, like "0.8"
OL_TOPP    equ 32               ; text
OL_REPEAT  equ 40               ; text, repeat penalty
OL_THINK   equ 48               ; text: true, false, low, medium or high
OL_DRAFT   equ 56               ; text, tokens the draft model guesses ahead (ollama only)
OL_SEED    equ 64               ; always sent
OL_MAX     equ 72               ; tokens in the answer
OL_CTX     equ 80               ; this and the next two are only for ollama, and it loads the
OL_THREADS equ 88               ; model again when one of them isn't what it was last time
OL_CPU     equ 96               ; 1 = keep it off the gpu
OL_WAIT    equ 104              ; ms until we give up on it (winhttp is up to 4 s late), 0 = 10 minutes
; and this is what came back, all of it good until the next one
OL_TEXT    equ 112              ; the reply, 0 terminated. after OE_HTTP what the server had to say
OL_TLEN    equ 120
OL_THOUGHT equ 128              ; its thinking, 0 terminated
OL_HLEN    equ 136
OL_NPROMPT equ 144              ; tokens
OL_NTOK    equ 152              ; tokens written, with the thinking
OL_ENDED   equ 160              ; 1 = it was done, 0 = it ran into OL_MAX
OL_STATUS  equ 168              ; http status
OL_RAW     equ 176              ; the answer as it came, 0 terminated
OL_RLEN    equ 184
OL_BODY    equ 192              ; what got sent. free to use between requests
OL_REQ     equ 200              ; winhttp's handle while it's waiting for the answer
OL_GONE    equ 208              ; 1 after ollama_cancel, nothing gets sent with it any more
OL_WHOLE   equ 216              ; the caller's too: 1 = say no to a chat that doesn't fit the context.
                                ; ollama cuts it down and keeps quiet about it otherwise
OL_SIZE    equ 224

OM_ROLE    equ 0                ; ROLE_SYSTEM, ROLE_USER or ROLE_ASSIST, see docs.inc
OM_TEXT    equ 8
OM_LEN     equ 16
OM_SIZE    equ 24

OL_RAWCAP  equ 2 << 20
OL_BODYCAP equ 1 << 20

; what ollama_chat says
OE_OK      equ 0
OE_DOWN    equ 1                ; nobody there, or it hung up
OE_TIME    equ 2                ; no answer within OL_WAIT
OE_HTTP    equ 3                ; it said no, OL_STATUS and OL_TEXT have the details
OE_BAD     equ 4                ; an answer we can't read, or the messages don't fit
