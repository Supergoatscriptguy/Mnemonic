; many conversations on the card at once, chat/gbatch.asm. include after lib.inc

extern gb_open, gb_close, gb_add, gb_share, gb_more, gb_drop, gb_run
extern gb_done, gb_see, gb_special, gb_live, gb_free, gb_refs, gb_wrote, gb_read, gb_runs

GB_LONG equ -1                 ; gb_more: the message is too long, nothing was changed

; a conversation
CV_STATE  equ 0                 ; u32
CV_CUT    equ 4                 ; u32, 1 = the reply got cut off
CV_TOKS   equ 8                 ; -> u16, all its tokens
CV_N      equ 16                ; how many
CV_POS    equ 24                ; how many of them are in the cache
CV_START  equ 32                ; where the reply begins
CV_LEN    equ 40                ; its tokens
CV_LIMIT  equ 48                ; at most
CV_TAG    equ 56                ; the caller's
CV_KEEP   equ 64                ; u32, 1 = stays when the reply is over, for gb_more
CV_SLOT   equ 68                ; u32
CV_WAIT   equ 72                ; -> the one that is still reading the pages we share, or 0
CV_SHARED equ 80                ; tokens in those pages
CV_NPG    equ 88                ; pages it has
CV_NEXT   equ 96                ; the token it drew last
CV_RNG    equ 104               ; its own generator
CV_SIZE   equ 136

CV_FREE   equ 0
CV_READ   equ 1                 ; tokens to read before it can write
CV_WRITE  equ 2                 ; a token per run
CV_IDLE   equ 3                 ; kept, its reply is over
