; the chat engine on the gpu, chat/geng.asm. include after lib.inc and chat/model.inc

extern gc_opts, gc_pick, gc_open, gc_close, gc_step, gc_feed, gc_eval, gc_run, gc_head, gc_fetch
extern gc_on, gc_f32, gc_fast, gc_limit, gc_tok, gc_put, gc_pages, gc_npg, gc_bytes
extern gc_w, gc_e

GC_NOBODY equ 0xffffffff        ; a slot in gc_put: the row belongs to no one
