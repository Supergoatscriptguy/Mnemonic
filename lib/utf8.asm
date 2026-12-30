; every program runs with utf-8 as its ansi code page: the command line comes in as
; utf-8 (windows converts it from utf-16 once, at the start), and CreateFileA and the
; rest take utf-8 paths. windows 10 1903 and up, older ones ignore it.
; that's set in a manifest, and a manifest is a resource, so here's a resource section
; by hand: type 24 (manifest), id 1, language 1033. nothing refers to it by name, it
; only has to be linked in
default rel
bits 64

section .rsrc rdata align=4
root:
    dd 0, 0, 0                  ; no flags, time or version
    dw 0, 1                     ; named entries, id entries
    dd 24, 0x80000000 + type - root
type:
    dd 0, 0, 0
    dw 0, 1
    dd 1, 0x80000000 + lang - root
lang:
    dd 0, 0, 0
    dw 0, 1
    dd 1033, entry - root
entry:
    dd text wrt ..imagebase, textlen, 0, 0
text:
    db '<?xml version="1.0" encoding="UTF-8"?>'
    db '<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">'
    db '<application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings>'
    db '<activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>'
    db '</windowsSettings></application></assembly>'
textlen equ $ - text
