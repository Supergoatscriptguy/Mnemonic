; drawing for pickgui, see paint.asm. include after lib.inc

extern cv_init, cv_size, cv_dpi, cv_save
extern cv_dc, cv_bits, cv_w, cv_h, dpi, scale, clip_t, clip_b
extern box, frame, fade, font, label, text_w, wrap_text, draw_lines
extern flush_text, fonts, lineh, texth

F_TEXT  equ 0
F_SMALL equ 1
F_BOLD  equ 2
F_BIG   equ 3
F_ICON  equ 4
NFONT   equ 5

DT_LEFT   equ 0
DT_CENTER equ 1
DT_RIGHT  equ 2

; sizes are written for a 96 dpi screen: px eax, 12 is 12 of those in real pixels
%macro px 2
    imul %1, [scale], %2
    add %1, 0x8000
    shr %1, 16
%endmacro
