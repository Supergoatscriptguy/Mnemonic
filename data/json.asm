; just enough json to talk to ollama: find a key, read a string, write one.
; everything is 0 terminated text
default rel
bits 64

section .text

; rcx = at a value. rax = just past it
global json_skip
json_skip:
    xor edx, edx                ; how deep we are
.next:
    mov al, [rcx]
    test al, al
    jz .out
    inc rcx
    cmp al, '"'
    je .str
    cmp al, '{'
    je .in
    cmp al, '['
    je .in
    cmp al, '}'
    je .close
    cmp al, ']'
    je .close
    cmp al, ','
    jne .next
    test edx, edx
    jnz .next
    dec rcx                     ; a number or a literal ends at the comma
.out:
    mov rax, rcx
    ret
.in:
    inc edx
    jmp .next
.close:
    dec edx
    jg .next
    jz .out
    dec rcx                     ; this one closes whatever the value is in
    jmp .out
.str:
    mov al, [rcx]
    test al, al
    jz .out
    inc rcx
    cmp al, '"'
    je .strend
    cmp al, '\'
    jne .str
    cmp byte [rcx], 0
    je .out
    inc rcx
    jmp .str
.strend:
    test edx, edx
    jnz .next
    jmp .out

; rcx = an object, rdx = key. rax = its value, or 0
global json_key
json_key:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    cmp byte [rsi], '{'
    jne .none
    inc rsi
.pair:
    mov al, [rsi]
    cmp al, '"'
    je .name
    test al, al
    jz .none
    cmp al, '}'
    je .none
    inc rsi                     ; commas and spaces
    jmp .pair
.name:
    xor ebx, ebx
.cmp:
    mov al, [rdi+rbx]
    test al, al
    jz .end
    cmp al, [rsi+rbx+1]
    jne .diff
    inc rbx
    jmp .cmp
.end:
    cmp byte [rsi+rbx+1], '"'
    jne .diff
    mov ebx, 1
    jmp .value
.diff:
    xor ebx, ebx
.value:
    mov rcx, rsi
    call json_skip
    mov rsi, rax
.colon:
    mov al, [rsi]
    test al, al
    jz .none
    inc rsi
    cmp al, ':'
    jne .colon
.space:
    cmp byte [rsi], ' '
    jne .got
    inc rsi
    jmp .space
.got:
    mov rax, rsi
    test ebx, ebx
    jnz .done
    mov rcx, rsi
    call json_skip
    mov rsi, rax
    jmp .pair
.none:
    xor eax, eax
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = dst, rdx = at a string's opening quote. the text without the escapes goes to dst,
; 0 terminated, rax = its end. anything that isn't a string comes out empty
global json_text
json_text:
    push rsi
    push rdi
    sub rsp, 40
    mov rdi, rcx
    mov rsi, rdx
    cmp byte [rsi], '"'
    jne .done
    inc rsi
.next:
    lodsb
    test al, al
    jz .done
    cmp al, '"'
    je .done
    cmp al, '\'
    je .esc
.put:
    stosb
    jmp .next
.esc:
    lodsb
    test al, al
    jz .done
    cmp al, 'u'
    je .u
    cmp al, 'n'
    je .n
    cmp al, 't'
    je .t
    cmp al, 'r'
    je .next                    ; who needs them
    cmp al, 'b'
    je .next
    cmp al, 'f'
    je .next
    jmp .put                    ; \" \\ \/
.n:
    mov al, 10
    jmp .put
.t:
    mov al, ' '
    jmp .put
.u:
    call hex4
    mov ecx, eax
    and ecx, 0xfc00
    cmp ecx, 0xd800
    jne .bmp
    cmp word [rsi], '\u'        ; the other half of the pair
    jne .bad
    mov r8d, eax
    add rsi, 2
    call hex4
    sub r8d, 0xd800
    shl r8d, 10
    lea eax, [rax+r8-0xdc00+0x10000]
    cmp eax, 0x110000
    jae .bad
    jmp .utf8
.bmp:
    cmp ecx, 0xdc00
    je .bad
.utf8:
    test eax, eax
    jz .next
    cmp eax, 0x80
    jb .put
    mov ecx, eax
    cmp eax, 0x800
    jae .three
    shr eax, 6
    or al, 0xc0
    stosb
    jmp .last
.three:
    cmp eax, 0x10000
    jae .four
    shr eax, 12
    or al, 0xe0
    stosb
    jmp .mid
.four:
    shr eax, 18
    or al, 0xf0
    stosb
    mov eax, ecx
    shr eax, 12
    and al, 0x3f
    or al, 0x80
    stosb
.mid:
    mov eax, ecx
    shr eax, 6
    and al, 0x3f
    or al, 0x80
    stosb
.last:
    mov eax, ecx
    and al, 0x3f
    or al, 0x80
    jmp .put
.bad:
    mov al, '?'
    jmp .put
.done:
    mov byte [rdi], 0
    mov rax, rdi
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rsi = 4 hex digits. eax = the number, rsi moves past them. only touches rax, rcx, rdx
hex4:
    xor eax, eax
    mov ecx, 4
.digit:
    movzx edx, byte [rsi]
    test edx, edx
    jz .done
    inc rsi
    sub edx, '0'
    cmp edx, 10
    jb .add
    or edx, 0x20                ; 'a' - '0' is 0x31, 'A' - '0' is 0x11
    sub edx, 0x27
.add:
    shl eax, 4
    and edx, 15
    or eax, edx
    dec ecx
    jnz .digit
.done:
    ret

; rcx = dst, rdx = text, r8 = length. writes it escaped, without quotes around it. rax = end
global json_quote
json_quote:
    push rsi
    push rdi
    mov rdi, rcx
    mov rsi, rdx
    lea r8, [rdx+r8]
.next:
    cmp rsi, r8
    jae .done
    lodsb
    cmp al, '"'
    je .slash
    cmp al, '\'
    je .slash
    cmp al, ' '
    jae .put
    cmp al, 10
    je .n
    mov al, ' '                 ; tabs and other control characters
.put:
    stosb
    jmp .next
.n:
    mov ax, '\n'
    stosw
    jmp .next
.slash:
    mov byte [rdi], '\'
    inc rdi
    jmp .put
.done:
    mov rax, rdi
    pop rdi
    pop rsi
    ret
