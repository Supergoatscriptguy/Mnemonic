; talks to a local model server: ollama, or anything with the openai style api (vllm).
; winhttp, the request's json, and taking the answer apart. nothing in here prints or
; quits, whoever calls it gets an OE_ code. see ollama.inc for the two structs.
; programs that use it need: ; uses: data\json data\ollama   and   ; libs: winhttp.lib
default rel
bits 64
%include "lib.inc"
%include "data/docs.inc"
%include "data/ollama.inc"

extern json_key, json_text, json_quote
extern WinHttpOpen, WinHttpConnect, WinHttpOpenRequest, WinHttpSendRequest, WinHttpSetTimeouts
extern WinHttpSetOption, WinHttpReceiveResponse, WinHttpQueryHeaders, WinHttpReadData, WinHttpCloseHandle
extern GetLastError

TIMEOUT equ 12002               ; ERROR_WINHTTP_TIMEOUT

section .rdata
agent    dw __?utf16?__("Mnemonic/1.0"), 0
v_post   dw __?utf16?__("POST"), 0
v_get    dw __?utf16?__("GET"), 0
p_chat   dw __?utf16?__("/api/chat"), 0
p_ver    dw __?utf16?__("/api/version"), 0
p_comp   dw __?utf16?__("/v1/chat/completions"), 0
p_mods   dw __?utf16?__("/v1/models"), 0
ctype    dw __?utf16?__("Content-Type: application/json"), 0
s_true   db "true", 0
s_false  db "false", 0
r_sys    db "system", 0
r_user   db "user", 0
r_asst   db "assistant", 0
j_msg    db "message", 0
j_text   db "content", 0
j_think  db "thinking", 0
j_why    db "done_reason", 0
j_ntok   db "eval_count", 0
j_npr    db "prompt_eval_count", 0
j_ch     db "choices", 0
j_fin    db "finish_reason", 0
j_use    db "usage", 0
j_ctok   db "completion_tokens", 0
j_ptok   db "prompt_tokens", 0
j_reas   db "reasoning_content", 0
j_reas2  db "reasoning", 0
j_err    db "error", 0
j_det    db "detail", 0
align 8
roles    dq r_sys, r_user, r_asst

section .text

; append a zero terminated string, or a number, at rdi
%macro putz 1
    mov rdx, %1
    mov rcx, rdi
    call fmt_str
    mov rdi, rax
%endmacro
%macro putn 1
    mov rdx, %1
    mov rcx, rdi
    call fmt_dec
    mov rdi, rax
%endmacro
; "name":value if the field isn't 0
%macro optz 2
    cmp qword [rbx+%2], 0
    je %%no
    emit ',"', %1, '":'
    putz [rbx+%2]
%%no:
%endmacro
%macro optn 2
    cmp qword [rbx+%2], 0
    je %%no
    emit ',"', %1, '":'
    putn [rbx+%2]
%%no:
%endmacro

; rcx = connection, rdx = host, r8d = port, r9d = API_ number. eax = 1 if it worked.
; nothing gets sent yet, ollama_alive is for that
global ollama_open
ollama_open:
    push rbx
    push rsi
    push rdi
    sub rsp, 560
    mov rbx, rcx
    mov esi, r8d
    mov [rbx+OC_API], r9
    mov qword [rbx+OC_CONN], 0
    lea rdi, [rsp+48]           ; the host in utf-16
    xor ecx, ecx
.wide:
    movzx eax, byte [rdx+rcx]
    mov [rdi+rcx*2], ax
    inc ecx
    test eax, eax
    jz .named
    cmp ecx, 255
    jb .wide
    mov word [rdi+rcx*2], 0
.named:
    lea rcx, [agent]
    mov edx, 1                  ; WINHTTP_ACCESS_TYPE_NO_PROXY
    xor r8d, r8d
    xor r9d, r9d
    mov qword [rsp+32], 0
    call WinHttpOpen
    mov [rbx+OC_SESSION], rax
    test rax, rax
    jz .done
    mov rcx, rax
    mov rdx, rdi
    mov r8d, esi
    xor r9d, r9d
    call WinHttpConnect
    mov [rbx+OC_CONN], rax
    test rax, rax
    setnz al
    movzx eax, al
.done:
    add rsp, 560
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = connection, with no request going on
global ollama_close
ollama_close:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov rcx, [rbx+OC_CONN]
    test rcx, rcx
    jz .session
    call WinHttpCloseHandle
.session:
    mov rcx, [rbx+OC_SESSION]
    test rcx, rcx
    jz .done
    call WinHttpCloseHandle
.done:
    mov qword [rbx+OC_CONN], 0
    mov qword [rbx+OC_SESSION], 0
    add rsp, 32
    pop rbx
    ret

; rcx = connection. eax = 1 if somebody answers within 10 seconds, whatever they say
global ollama_alive
ollama_alive:
    sub rsp, 40
    xor edx, edx
    call http
    test eax, eax
    setz al
    movzx eax, al
    add rsp, 40
    ret

; rcx = request. clears it and gets its buffers. eax = 0 if there's no memory for them
global ollama_new
ollama_new:
    push rbx
    push rdi
    sub rsp, 40
    mov rbx, rcx
    mov rdi, rcx
    mov ecx, OL_SIZE / 8
    xor eax, eax
    rep stosq
    mov ecx, OL_RAWCAP
    call mem_try
    mov [rbx+OL_RAW], rax
    test rax, rax
    jz .none
    mov ecx, OL_BODYCAP
    call mem_try
    mov [rbx+OL_BODY], rax
    test rax, rax
    jz .none
    ; the thinking and the reply share one, text without its escapes only gets shorter
    mov ecx, OL_RAWCAP + 16
    call mem_try
    mov [rbx+OL_THOUGHT], rax
    test rax, rax
    jz .none
    inc rax
    mov [rbx+OL_TEXT], rax
    mov eax, 1
.out:
    add rsp, 40
    pop rdi
    pop rbx
    ret
.none:
    mov rcx, rbx
    call ollama_free
    xor eax, eax
    jmp .out

; rcx = request. one that didn't get all its buffers is fine too
global ollama_free
ollama_free:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov rcx, [rbx+OL_RAW]
    call mem_free
    mov rcx, [rbx+OL_BODY]
    call mem_free
    mov rcx, [rbx+OL_THOUGHT]
    call mem_free
    add rsp, 32
    pop rbx
    ret

; rcx = connection, rdx = request. writes the json to OL_BODY. rax = its length, 0 if the
; messages are too long. ollama takes a chat without messages as "load the model"
global ollama_body
ollama_body:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rdx
    mov r13, [rcx+OC_API]
    ; escaping can double them
    mov eax, 4096
    mov rcx, [rbx+OL_NMSG]
    mov rdx, [rbx+OL_MSGS]
.size:
    test rcx, rcx
    jz .fits
    mov r8, [rdx+OM_LEN]
    lea rax, [rax+r8*2+64]
    add rdx, OM_SIZE
    dec rcx
    jmp .size
.fits:
    cmp rax, OL_BODYCAP
    ja .big
    mov rdi, [rbx+OL_BODY]
    emit '{"model":"'
    mov rdx, [rbx+OL_MODEL]
    mov r8, rdx
.len:
    inc r8
    cmp byte [r8-1], 0
    jne .len
    dec r8
    sub r8, rdx
    mov rcx, rdi
    call json_quote
    mov rdi, rax
    emit '","stream":false'
    cmp r13, API_OPENAI
    je .openai
    emit ',"keep_alive":"15m"'
    mov r12, [rbx+OL_THINK]
    test r12, r12
    jz .opts
    emit ',"think":'
    mov rcx, r12
    lea rdx, [s_true]
    call streq
    je .bare
    mov rcx, r12
    lea rdx, [s_false]
    call streq
    je .bare
    mov byte [rdi], '"'
    inc rdi
    putz r12
    mov byte [rdi], '"'
    inc rdi
    jmp .opts
.bare:
    putz r12
.opts:
    emit ',"options":{"seed":'
    putn [rbx+OL_SEED]
    optn "num_ctx", OL_CTX
    optn "num_predict", OL_MAX
    optn "num_thread", OL_THREADS
    cmp qword [rbx+OL_CPU], 0
    je .gpu
    emit ',"num_gpu":0'         ; layers on the gpu, it's not a count of cards
.gpu:
    optz "draft_num_predict", OL_DRAFT
    optz "temperature", OL_TEMP
    optz "top_p", OL_TOPP
    optz "repeat_penalty", OL_REPEAT
    mov byte [rdi], '}'
    inc rdi
    jmp .msgs
.openai:
    emit ',"seed":'
    putn [rbx+OL_SEED]
    optn "max_tokens", OL_MAX
    optz "temperature", OL_TEMP
    optz "top_p", OL_TOPP
    optz "repetition_penalty", OL_REPEAT
    mov r12, [rbx+OL_THINK]
    test r12, r12
    jz .msgs
    emit ',"chat_template_kwargs":{"enable_thinking":'
    mov rcx, r12
    lea rdx, [s_false]
    call streq
    lea rdx, [s_false]
    lea rax, [s_true]
    cmovne rdx, rax
    mov rcx, rdi
    call fmt_str
    mov rdi, rax
    mov byte [rdi], '}'
    inc rdi
.msgs:
    emit ',"messages":['
    mov r12, [rbx+OL_MSGS]
    xor r13d, r13d
.msg:
    cmp r13, [rbx+OL_NMSG]
    jae .end
    test r13, r13
    jz .role
    mov byte [rdi], ','
    inc rdi
.role:
    emit '{"role":"'
    mov rax, [r12+OM_ROLE]
    lea rcx, [roles]
    putz [rcx+rax*8]
    emit '","content":"'
    mov rcx, rdi
    mov rdx, [r12+OM_TEXT]
    mov r8, [r12+OM_LEN]
    call json_quote
    mov rdi, rax
    mov word [rdi], '"}'
    add rdi, 2
    add r12, OM_SIZE
    inc r13
    jmp .msg
.end:
    mov word [rdi], ']}'
    mov byte [rdi+2], 0
    lea rax, [rdi+2]
    sub rax, [rbx+OL_BODY]
    jmp .done
.big:
    xor eax, eax
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; zf set if the strings at rcx and rdx are the same
streq:
    mov al, [rcx]
    cmp al, [rdx]
    jne .done
    inc rcx
    inc rdx
    test al, al
    jnz streq
.done:
    ret

; rcx = connection, rdx = request. sends it and waits for the answer. eax = OE_ code.
; the connection can be shared, the request can't
global ollama_chat
ollama_chat:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rcx
    mov rbx, rdx
    mov rax, [rbx+OL_THOUGHT]
    mov word [rax], 0           ; both of them empty
    inc rax
    mov [rbx+OL_TEXT], rax
    xor eax, eax
    mov [rbx+OL_TLEN], rax
    mov [rbx+OL_HLEN], rax
    mov [rbx+OL_NTOK], rax
    mov [rbx+OL_NPROMPT], rax
    mov [rbx+OL_ENDED], rax
    mov [rbx+OL_STATUS], rax
    mov [rbx+OL_RLEN], rax
    call ollama_body            ; rcx and rdx are still what we got
    test rax, rax
    jz .bad
    mov [rbx+OL_RLEN], rax      ; http wants to know
    mov rcx, rsi
    mov rdx, rbx
    call http
    cmp eax, OE_HTTP
    je .no
    test eax, eax
    jnz .done
    mov rcx, rbx
    call ollama_read
    jmp .done
.no:
    call complaint
    mov eax, OE_HTTP
    jmp .done
.bad:
    mov eax, OE_BAD
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rbx = request with an error page in OL_RAW. finds the part that's for people.
; ollama has "error":"...", vllm an object in there, or "detail" if the path is wrong
complaint:
    sub rsp, 40
    mov rcx, [rbx+OL_RAW]
    lea rdx, [j_err]
    call json_key
    test rax, rax
    jz .msg
    cmp byte [rax], '{'
    jne .have
    mov rcx, rax
    lea rdx, [j_msg]
    call json_key
    jmp .try
.msg:
    mov rcx, [rbx+OL_RAW]
    lea rdx, [j_msg]
    call json_key
    test rax, rax
    jnz .have
    mov rcx, [rbx+OL_RAW]
    lea rdx, [j_det]
    call json_key
.try:
    test rax, rax
    jz .done
.have:
    mov rcx, [rbx+OL_TEXT]
    mov rdx, rax
    call json_text
    sub rax, [rbx+OL_TEXT]
    mov [rbx+OL_TLEN], rax
.done:
    add rsp, 40
    ret

; rcx = a request that another thread is waiting for in ollama_chat. that gets OE_DOWN
; right away, and the server sees us hang up. the request has to be there still, and it
; can't be used again
global ollama_cancel
ollama_cancel:
    mov qword [rcx+OL_GONE], 1
    xor eax, eax
    xchg [rcx+OL_REQ], rax      ; whoever takes it out of there closes it
    mov rcx, rax
    test rax, rax
    jnz WinHttpCloseHandle
    ret

; rcx = connection, rdx = request with its body written and the length in OL_RLEN, or 0
; to only see if there's an answer. eax = OE_ code. winhttp keeps the tcp connection
; open for the next one by itself
http:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 88
    mov rbx, rdx
    mov rsi, [rcx+OC_API]
    xor r14d, r14d
    mov edi, OE_DOWN
    mov rcx, [rcx+OC_CONN]
    test rbx, rbx
    jz .probe
    mov r14, [rbx+OL_RLEN]
    mov qword [rbx+OL_RLEN], 0
    mov r13d, 600000
    cmp qword [rbx+OL_WAIT], 0
    cmovne r13, [rbx+OL_WAIT]
    lea rdx, [v_post]
    lea r8, [p_chat]
    lea rax, [p_comp]
    jmp .open
.probe:
    mov r13d, 10000
    lea rdx, [v_get]
    lea r8, [p_ver]
    lea rax, [p_mods]
.open:
    cmp rsi, API_OPENAI
    cmove r8, rax
    xor r9d, r9d
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0
    mov qword [rsp+48], 0
    call WinHttpOpenRequest
    test rax, rax
    jz .out
    mov r12, rax
    test rbx, rbx
    jz .limits
    xchg [rbx+OL_REQ], rax
    cmp qword [rbx+OL_GONE], 0
    jne .close
.limits:
    ; nothing comes back until the whole answer is written, and there's a separate limit
    ; for the headers that's 90 s if it's left alone
    mov rcx, r12
    mov edx, 10000
    mov r8d, 10000
    mov r9d, 60000
    mov [rsp+32], r13
    call WinHttpSetTimeouts
    mov [rsp+64], r13d
    mov rcx, r12
    mov edx, 7                  ; WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT
    lea r8, [rsp+64]
    mov r9d, 4
    call WinHttpSetOption
    mov rcx, r12
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    test rbx, rbx
    jz .send
    lea rdx, [ctype]
    mov r8d, -1
    mov r9, [rbx+OL_BODY]
.send:
    mov [rsp+32], r14
    mov [rsp+40], r14
    mov qword [rsp+48], 0
    call WinHttpSendRequest
    test eax, eax
    jz .close
    mov rcx, r12
    xor edx, edx
    call WinHttpReceiveResponse
    test eax, eax
    jz .failed
    mov dword [rsp+64], 0
    mov dword [rsp+72], 4
    mov rcx, r12
    mov edx, 19 | 0x20000000    ; STATUS_CODE as a number
    xor r8d, r8d
    lea r9, [rsp+64]
    lea rax, [rsp+72]
    mov [rsp+32], rax
    mov qword [rsp+40], 0
    call WinHttpQueryHeaders
    test eax, eax
    jz .close
    test rbx, rbx
    jz .fine
    mov r14, [rbx+OL_RAW]
    xor esi, esi                ; bytes so far
.read:
    mov r8d, OL_RAWCAP - 1
    sub r8d, esi
    jbe .toobig
    mov dword [rsp+72], 0
    mov rcx, r12
    lea rdx, [r14+rsi]
    lea r9, [rsp+72]
    call WinHttpReadData
    test eax, eax
    jz .failed
    mov eax, [rsp+72]
    add esi, eax
    test eax, eax
    jnz .read
.trim:
    ; ollama ends with a newline
    test esi, esi
    jz .whole
    cmp byte [r14+rsi-1], ' '
    ja .whole
    dec esi
    jmp .trim
.whole:
    mov byte [r14+rsi], 0
    mov [rbx+OL_RLEN], rsi
    mov eax, [rsp+64]
    mov [rbx+OL_STATUS], rax
    mov edi, OE_HTTP
    cmp eax, 200
    jne .close
.fine:
    xor edi, edi
    jmp .close
.toobig:
    mov edi, OE_BAD
    jmp .close
.failed:
    call GetLastError
    cmp eax, TIMEOUT
    jne .close
    mov edi, OE_TIME
.close:
    mov rcx, r12
    test rbx, rbx
    jz .shut
    xor ecx, ecx
    xchg [rbx+OL_REQ], rcx
    test rcx, rcx
    jz .out                     ; ollama_cancel did that
.shut:
    call WinHttpCloseHandle
.out:
    mov eax, edi
    add rsp, 88
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = object, rdx = key. rax = its number, 0 if it isn't there
number:
    sub rsp, 40
    call json_key
    test rax, rax
    jz .done
    mov rcx, rax
    call parse_int
.done:
    add rsp, 40
    ret

; rcx = request with an answer in OL_RAW, from either api. takes it apart, eax = OE_OK or
; OE_BAD. ollama_chat did this already, it's for answers that were kept in a file
global ollama_read
ollama_read:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rcx
    mov rdi, [rbx+OL_RAW]
    xor eax, eax
    mov [rbx+OL_ENDED], rax
    mov [rbx+OL_TLEN], rax
    mov [rbx+OL_HLEN], rax
    mov rcx, [rbx+OL_THOUGHT]
    mov word [rcx], 0
    inc rcx
    mov [rbx+OL_TEXT], rcx
    mov rcx, rdi
    lea rdx, [j_ch]
    call json_key
    test rax, rax
    jnz .choices
    ; ollama
    mov rcx, rdi
    lea rdx, [j_npr]
    call number
    mov [rbx+OL_NPROMPT], rax
    mov rcx, rdi
    lea rdx, [j_ntok]
    call number
    mov [rbx+OL_NTOK], rax
    mov rcx, rdi
    lea rdx, [j_why]
    call json_key
    mov r12, rax
    mov rcx, rdi
    lea rdx, [j_msg]
    call json_key
    test rax, rax
    jz .bad
    mov rsi, rax
    mov rcx, rax
    lea rdx, [j_think]
    call json_key
    jmp .thought
.choices:
    mov r13, rax
    mov rcx, rdi
    lea rdx, [j_use]
    call json_key
    test rax, rax
    jz .first
    mov rsi, rax
    mov rcx, rax
    lea rdx, [j_ptok]
    call number
    mov [rbx+OL_NPROMPT], rax
    mov rcx, rsi
    lea rdx, [j_ctok]
    call number
    mov [rbx+OL_NTOK], rax
.first:
    cmp byte [r13], '['
    jne .bad
.space:
    inc r13
    cmp byte [r13], ' '
    je .space
    mov rcx, r13
    lea rdx, [j_fin]
    call json_key
    mov r12, rax
    mov rcx, r13
    lea rdx, [j_msg]
    call json_key
    test rax, rax
    jz .bad
    mov rsi, rax
    mov rcx, rax
    lea rdx, [j_reas]           ; vllm renamed it at some point
    call json_key
    test rax, rax
    jnz .thought
    mov rcx, rsi
    lea rdx, [j_reas2]
    call json_key
.thought:
    ; rsi = the message, rax = its thinking, r12 = why it stopped
    test rax, rax
    jz .text
    mov rcx, [rbx+OL_THOUGHT]
    mov rdx, rax
    call json_text
    mov rcx, rax
    sub rcx, [rbx+OL_THOUGHT]
    mov [rbx+OL_HLEN], rcx
    inc rax
    mov [rbx+OL_TEXT], rax
.text:
    mov rcx, rsi
    lea rdx, [j_text]
    call json_key
    test rax, rax
    jz .bad
    mov rcx, [rbx+OL_TEXT]
    mov rdx, rax
    call json_text
    sub rax, [rbx+OL_TEXT]
    mov [rbx+OL_TLEN], rax
    test r12, r12
    jz .ok
    cmp dword [r12+1], 'stop'
    sete al
    movzx eax, al
    mov [rbx+OL_ENDED], rax
.ok:
    xor eax, eax
    jmp .done
.bad:
    mov eax, OE_BAD
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
