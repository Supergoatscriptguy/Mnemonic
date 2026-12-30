; stage 5 test: stop a training run half way, carry on from its checkpoint, and end
; up with exactly the same weights and adam state as a run that never stopped.
; runs bin\train.exe (the tiny preset) three times, on three little .tok files cut
; from the real ones, so the runs cross files. the stop is past the val (and the sample) at 20,
; so the rng and val loss in the checkpoint have been used by then.
; then all of it again with fp8=1 adam16=1: the fp8 weight copies get rebuilt on
; load, and the bf16 moments go through the f32 ones in the checkpoint. and again
; with muon=1, whose momentum sits in adam's m, and with fp8_logits=1 (an fp8 copy
; of E the step forgot to redo would show: the resumed run rebuilds it). last, a
; straight run with
; recompute=1 on two streams has to end on the same bytes as the fp8 one.
; then the trainer's guards: init= (the weights and nothing else), a run that
; turns to nan (stops, the good checkpoint stays), each part of that guard by
; itself, a misspelled setting and a cfg line without '='.
; and save_bg=1's files have to be the foreground writer's, and a stop while one is
; still being written has to resume. "resume save_bg=1" (or any one key=value)
; puts that on every run above too.
; then what the trainer refuses (settings that can't work, a val file that's also
; training data however it's spelled, another tokenizer, muon on adam's state),
; and a micro-batch without a single chat target, which has to change nothing.
; also: gen= goes by tok= and not the data, a data set has to be one tokenizer's
; and val= has to be from the same one (a file with no hash is tokenizer.bin's),
; and a run that stops says which checkpoint is the last good one
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "train/train.inc"
%include "test/check.inc"

extern CreateProcessA, WaitForSingleObject, GetExitCodeProcess, TerminateProcess, CloseHandle
extern GetCurrentDirectoryA, RemoveDirectoryA

section .rdata
run_a    db "bin\train.exe tiny run=restest_a data=scratch\restest\*.tok", 0
run_b1   db "bin\train.exe tiny run=restest_b data=scratch\restest\*.tok stop_at=23", 0
run_b2   db "bin\train.exe tiny run=restest_b data=scratch\restest\*.tok", 0
s_scr    db "scratch", 0
s_dir    db "scratch\restest", 0
src      db "datasets\fineweb\shard_00000.tok", 0
dst      db "scratch\restest\part_0.tok", 0
PARTTOK  equ 10000              ; ~9.8 tiny steps per file
pat_a    db "checkpoints\restest_a\*.ckpt", 0
pat_b    db "checkpoints\restest_b\*.ckpt", 0
log_a    db "logs\restest_a.log", 0
log_b    db "logs\restest_b.log", 0
mid_b    db "checkpoints\restest_b\step_00000023.ckpt", 0
end_a    db "checkpoints\restest_a\step_00000040.ckpt", 0
end_b    db "checkpoints\restest_b\step_00000040.ckpt", 0
e_spawn  db "CreateProcess failed", 0
run_c    db "bin\train.exe tiny run=restest_c data=scratch\restest\*.tok fp8=1 adam16=1", 0
run_d1   db "bin\train.exe tiny run=restest_d data=scratch\restest\*.tok stop_at=23 fp8=1 adam16=1", 0
run_d2   db "bin\train.exe tiny run=restest_d data=scratch\restest\*.tok fp8=1 adam16=1", 0
pat_c    db "checkpoints\restest_c\*.ckpt", 0
pat_d    db "checkpoints\restest_d\*.ckpt", 0
log_c    db "logs\restest_c.log", 0
log_d    db "logs\restest_d.log", 0
mid_d    db "checkpoints\restest_d\step_00000023.ckpt", 0
end_c    db "checkpoints\restest_c\step_00000040.ckpt", 0
end_d    db "checkpoints\restest_d\step_00000040.ckpt", 0
run_e    db "bin\train.exe tiny run=restest_e data=scratch\restest\*.tok fp8=1 adam16=1 muon=1", 0
run_f1   db "bin\train.exe tiny run=restest_f data=scratch\restest\*.tok stop_at=23 fp8=1 adam16=1 muon=1", 0
run_f2   db "bin\train.exe tiny run=restest_f data=scratch\restest\*.tok fp8=1 adam16=1 muon=1", 0
pat_e    db "checkpoints\restest_e\*.ckpt", 0
pat_f    db "checkpoints\restest_f\*.ckpt", 0
log_e    db "logs\restest_e.log", 0
log_f    db "logs\restest_f.log", 0
mid_f    db "checkpoints\restest_f\step_00000023.ckpt", 0
end_e    db "checkpoints\restest_e\step_00000040.ckpt", 0
end_f    db "checkpoints\restest_f\step_00000040.ckpt", 0
run_g    db "bin\train.exe tiny run=restest_g data=scratch\restest\*.tok fp8=1 adam16=1 recompute=1 streams=2", 0
pat_g    db "checkpoints\restest_g\*.ckpt", 0
log_g    db "logs\restest_g.log", 0
end_g    db "checkpoints\restest_g\step_00000040.ckpt", 0
m_recomp db "recompute=1 on two streams ends on the same bytes", 0
; save every 3 steps in the foreground and the background, then compare
run_r    db "bin\train.exe tiny run=restest_r data=scratch\restest\*.tok save_every=3 keep=0 save_bg=0", 0
run_s    db "bin\train.exe tiny run=restest_s data=scratch\restest\*.tok save_every=3 keep=0 save_bg=1", 0
run_t    db "bin\train.exe tiny run=restest_t data=scratch\restest\*.tok save_every=3 keep=0 save_bg=0 adam16=1 muon=1", 0
run_u    db "bin\train.exe tiny run=restest_u data=scratch\restest\*.tok save_every=3 keep=0 save_bg=1 adam16=1 muon=1", 0
pat_r    db "checkpoints\restest_r\*.ckpt", 0
pat_s    db "checkpoints\restest_s\*.ckpt", 0
pat_t    db "checkpoints\restest_t\*.ckpt", 0
pat_u    db "checkpoints\restest_u\*.ckpt", 0
rr03      db "checkpoints\restest_r\step_00000003.ckpt", 0
s03      db "checkpoints\restest_s\step_00000003.ckpt", 0
rr24      db "checkpoints\restest_r\step_00000024.ckpt", 0
s24      db "checkpoints\restest_s\step_00000024.ckpt", 0
rr40      db "checkpoints\restest_r\step_00000040.ckpt", 0
s40      db "checkpoints\restest_s\step_00000040.ckpt", 0
t03      db "checkpoints\restest_t\step_00000003.ckpt", 0
u03      db "checkpoints\restest_u\step_00000003.ckpt", 0
t40      db "checkpoints\restest_t\step_00000040.ckpt", 0
u40      db "checkpoints\restest_u\step_00000040.ckpt", 0
; a save every step and keep=2, stopped at 23 with 22's still on its way out
run_m1   db "bin\train.exe tiny run=restest_m data=scratch\restest\*.tok save_every=1 keep=2 save_bg=1 stop_at=23", 0
run_m2   db "bin\train.exe tiny run=restest_m data=scratch\restest\*.tok save_every=1 keep=2 save_bg=1", 0
pat_m    db "checkpoints\restest_m\*.ckpt", 0
mid_m    db "checkpoints\restest_m\step_00000023.ckpt", 0
old_m    db "checkpoints\restest_m\step_00000021.ckpt", 0
end_m    db "checkpoints\restest_m\step_00000040.ckpt", 0
m_bg     db "background saves are the foreground writer's files", 0
m_mend   db "and ends on the straight run's bytes", 0
align 8
bgsame   dq rr03, s03, rr24, s24, rr40, s40, t03, u03, t40, u40, 0
bgruns   dq run_r, pat_r, run_s, pat_s, run_t, pat_t, run_u, pat_u, 0
run_h    db "bin\train.exe tiny run=restest_h data=scratch\restest\*.tok long_ctx=256 long_tokens=20480", 0
pat_h    db "checkpoints\restest_h\*.ckpt", 0
log_h    db "logs\restest_h.log", 0
end_h    db "checkpoints\restest_h\step_00000040.ckpt", 0
before_h db "checkpoints\restest_h\before_long.ckpt", 0
run_i    db "bin\train.exe tiny run=restest_i data=scratch\restest\*.tok init=checkpoints\restest_a\step_00000040.ckpt lr=0 stop_at=1", 0
pat_i    db "checkpoints\restest_i\*.ckpt", 0
log_i    db "logs\restest_i.log", 0
end_i    db "checkpoints\restest_i\step_00000001.ckpt", 0
m_reset  db "adam started from zero: v = 5 m^2 everywhere after the step", 0
m_noi    db "init= wrote a checkpoint like the one it started from", 0
run_n1   db "bin\train.exe tiny run=restest_n data=scratch\restest\*.tok stop_at=5", 0
run_n2   db "bin\train.exe tiny run=restest_n data=scratch\restest\*.tok lr=1e40", 0
run_n3   db "bin\train.exe tiny run=restest_n data=scratch\restest\*.tok lr=1e40 save_every=1 keep=1", 0
pat_n    db "checkpoints\restest_n\*.ckpt", 0
log_n    db "logs\restest_n.log", 0
end_n    db "checkpoints\restest_n\step_00000005.ckpt", 0
run_n4   db "bin\train.exe tiny run=restest_n data=scratch\restest\*.tok lr=1e40 save_every=1 keep=1 save_bg=1", 0
good_n   db "scratch\restest\good.ckpt", 0
s_nanmsg db "gradient norm isn't a number", 0
s_badmsg db "state aren't numbers", 0
m_kept   db "the good checkpoint is still there, unchanged", 0
run_k    db "bin\train.exe tiny run=restest_k data=scratch\restest\*.tok lerning_rate=1", 0
log_k    db "logs\restest_k.log", 0
; the settings in the log. a fresh run and its resume: the file's, then ours, with
; lr twice. and numbers and text in every shape that has to get through. the line
; break in the prompt must not start a line of its own in the log
%define S 'bin\train.exe tiny run=restest_set data=scratch\restest\*.tok prompt="Once', 10, 'step=9 C:\x *?" lr=1.6e-3 min_lr=0 tokens=5e9 seed=-1 clip=+1 temp=.7 wd=1E-1 until=2400 val_every=0 log_every=1 '
run_set1 db S, "stop_at=1", 0
run_set2 db S, "stop_at=2", 0
pat_set  db "checkpoints\restest_set\*.ckpt", 0
log_set  db "logs\restest_set.log", 0
; train\tiny.cfg's lines, then the command line above
%define NL 13, 10
%define F1 "n_layer=2", NL, "d_model=128", NL, "n_head=2", NL, "n_kv_head=1", NL, "ffn=384", NL, "ctx=128", NL
%define F2 "vocab=32768", NL, "micro=4", NL, "batch=1024", NL, "tokens=40960", NL, "lr=3e-3", NL, "warmup=5", NL
%define F3 "val_every=20", NL, "val_batches=2", NL, "log_every=5", NL, "save_every=1000", NL, "save_minutes=0", NL
%define F4 "keep=2", NL, "sample_len=16", NL
%define C1 "run=restest_set", NL, "data=scratch\restest\*.tok", NL, "prompt=Once step=9 C:\x *?", NL, "lr=1.6e-3", NL
%define C2 "min_lr=0", NL, "tokens=5e9", NL, "seed=-1", NL, "clip=+1", NL, "temp=.7", NL, "wd=1E-1", NL
%define C3 "until=2400", NL, "val_every=0", NL, "log_every=1", NL
set_1    db "start step=0", NL, F1, F2, F3, F4, C1, C2, C3, "stop_at=1", NL, 0
set_2    db "start step=1", NL, F1, F2, F3, F4, C1, C2, C3, "stop_at=2", NL, 0
s_step1  db 10, "step=1 ", 0
s_step2  db 10, "step=2 ", 0
m_set1   db "a fresh run's log has the settings under its start line", 0
m_set2   db "and so has the resume's", 0
; values that aren't numbers, each on its own and one from a preset file that the
; command line overrides
%define B "bin\train.exe tiny run=restest_bad data=scratch\restest\*.tok stop_at=1 "
n_lr     db B, "lr=abc", 0
n_warm   db B, "warmup=10x", 0
n_muon   db B, "muon=true", 0
n_seed   db B, "seed=", 0
n_tok    db B, "tokens=5e9e", 0
n_dot    db B, "lr=.", 0
n_exp    db B, "warmup=5e", 0
n_until  db B, "until=23:30", 0
; a key that only starts like a text one, and something small after the number
n_gen    db B, "gen_count=abc", 0
n_comma  db B, "tokens=5,", 0
n_space  db B, 0x22, "lr=1 ", 0x22, 0
n_file   db "bin\train.exe ..\scratch\restest\badnum run=restest_bad stop_at=1 data=scratch\restest\*.tok warmup=5", 0
badnum   db "scratch\restest\badnum.cfg", 0
badn_add db 13, 10, "warmup = 10x", 13, 10
BADNLEN  equ $ - badn_add
align 8
notnums  dq n_lr, n_warm, n_muon, n_seed, n_tok, n_dot, n_exp, n_until, n_gen, n_comma, n_space
         dq n_file, 0
pat_bad  db "checkpoints\restest_bad\*.ckpt", 0
dir_bad  db "checkpoints\restest_bad", 0
log_bad  db "logs\restest_bad.log", 0
m_nan    db "refused with exit code 1, no log and no checkpoint folder", 0

; the guard's parts one at a time. p resumes from the good checkpoint with one thing
; poisoned in it, q is a chat file with nothing to learn: loss 0/0, gradients 0
s_dir_p  db "checkpoints\restest_p", 0
run_p    db "bin\train.exe tiny run=restest_p data=scratch\restest\*.tok stop_at=6", 0
pat_p    db "checkpoints\restest_p\*.ckpt", 0
log_p    db "logs\restest_p.log", 0
end_p    db "checkpoints\restest_p\step_00000005.ckpt", 0
bad_p    db "scratch\restest\bad.ckpt", 0
s_saved  db "saved step", 0
m_gnorm  db "a finite loss with an inf gradient norm stops too, exit code 6", 0
m_vinf   db "inf in adam's v alone: the save is refused, exit code 6", 0
m_left   db "and the checkpoint it started from is untouched", 0
run_q    db "bin\train.exe tiny run=restest_q data=scratch\restest\none.chat stop_at=1", 0
pat_q    db "checkpoints\restest_q\*.ckpt", 0
log_q    db "logs\restest_q.log", 0
none_q   db "scratch\restest\none.chat", 0
part0    db "scratch\restest\part_0.tok", 0
tiny_cfg db "train\tiny.cfg", 0
noeq_cfg db "scratch\restest\noeq.cfg", 0
noeq_add db 13, 10, "stop_at = 1", 13, 10, "fp8 1", 13, 10
NOEQLEN  equ $ - noeq_add
run_l    db "bin\train.exe ..\scratch\restest\noeq run=restest_k", 0
m_stepa  db "before_long.ckpt is step 20, ctx 128", 0
m_stepb  db "the final one is step 40, ctx 256", 0
m_hash   db "the checkpoint names the data's tokenizer (offset 168)", 0
m_logval db "a validation step's log line has that step's val loss", 0
s_at20   db "step=20 ", 0
s_val    db " val=", 0
s_notgt  db "not one target token", 0

; settings that are refused (1), and their neighbors that run (stop_at=1: 2)
%define J "bin\train.exe tiny run=restest_j data=scratch\restest\*.tok "
%define V "bin\train.exe tiny run=restest_j stop_at=1 data=scratch\restest\part_2.tok "
r_batch  db J, "long_ctx=256 long_tokens=20480 batch=1536", 0
r_short  db J, "long_ctx=256 long_tokens=20480 tokens=10240", 0
r_b2     db J, "adam16=1 beta2=0.999 stop_at=1", 0
r_b2b    db J, "adam16=1 beta2=0.997 stop_at=1", 0
r_b2ok   db J, "adam16=1 beta2=0.996 stop_at=1", 0
r_b2f32  db J, "beta2=0.999 stop_at=1", 0
r_val1   db V, "val=SCRATCH\RESTEST\Part_2.TOK", 0
r_val2   db V, "val=scratch/restest/part_2.tok", 0
r_val3   db V, "val=.\scratch\..\scratch\restest\part_2.tok", 0
r_valok  db V, "val=scratch\restest\part_1.tok", 0
absa     db V, 'val="', 0
absb     db '\scratch\restest\part_2.tok"', 0
m_batch  db "long_ctx with a batch that isn't a multiple of micro x long_ctx", 0
m_short  db "tokens below long_tokens", 0
m_b2     db "adam16=1 beta2=0.999 is refused", 0
m_b2b    db "so is 0.997", 0
m_b2ok   db "0.996 runs", 0
m_b2f32  db "and 0.999 without adam16", 0
r_b1     db J, "adam16=1 beta1=0.999 stop_at=1", 0
r_b1ok   db J, "adam16=1 beta1=0.996 stop_at=1", 0
r_b1f32  db J, "beta1=0.999 stop_at=1", 0
r_mb     db J, "adam16=1 muon=1 muon_beta=0.999 stop_at=1", 0
r_mbok   db J, "adam16=1 muon=1 muon_beta=0.996 stop_at=1", 0
r_mbf32  db J, "muon=1 muon_beta=0.999 stop_at=1", 0
r_mboff  db J, "adam16=1 muon_beta=0.999 stop_at=1", 0
m_b1     db "adam16=1 beta1=0.999 is refused", 0
m_b1ok   db "0.996 runs", 0
m_b1f32  db "and 0.999 without adam16", 0
m_mb     db "adam16=1 muon=1 muon_beta=0.999 is refused", 0
m_mbok   db "0.996 runs", 0
m_mbf32  db "0.999 with f32 momentum runs", 0
m_mboff  db "and without muon the setting isn't looked at", 0
; data sets: part 0 as it is, with no hash (.old) and with another one (.alt)
%define X "bin\train.exe tiny run=restest_j stop_at=1 data=scratch\restest\"
r_mix    db X, "mix?.alt", 0
r_mixold db X, "mixo?.alt", 0
r_old    db X, "old?.alt", 0
mix_a    db "scratch\restest\mixa.alt", 0
mix_b    db "scratch\restest\mixb.alt", 0
mixo_a   db "scratch\restest\mixoa.alt", 0
mixo_b   db "scratch\restest\mixob.alt", 0
old_a    db "scratch\restest\olda.alt", 0
old_b    db "scratch\restest\oldb.alt", 0
m_mix    db "a data set with two tokenizers in it is refused", 0
m_mixold db "so is a file with no hash next to another tokenizer's", 0
m_oldok  db "next to tokenizer.bin's it's fine", 0
; a file with no hash on its own: trains, resumes, and goes with checkpoints
; named for tokenizer.bin or for nothing
noh      db "scratch\restest\noh.alt", 0
%define N "bin\train.exe tiny data=scratch\restest\noh.alt run="
r_noh1   db N, "restest_j stop_at=1", 0
r_noh2   db N, "restest_j stop_at=2", 0
r_nohp   db N, "restest_p stop_at=6", 0
end_j    db "checkpoints\restest_j\step_00000002.ckpt", 0
m_noh1   db "a file with no hash trains", 0
m_noh2   db "and resumes", 0
m_nohh   db "its checkpoint names tokenizer.bin", 0
m_nohn   db "a checkpoint naming tokenizer.bin goes with it", 0
m_nohu   db "so does one that names none", 0
; val= from another tokenizer than the data. otherv is other.alt under a second
; name, the val file is left out of the data pattern
otherv   db "scratch\restest\otherv.alt", 0
%define OV " val=scratch\restest\otherv.alt"
r_vdiff  db J, "stop_at=1", OV, 0
r_veval  db J, "eval=1", OV, 0
r_vnoh   db J, "stop_at=1 val=scratch\restest\noh.alt", 0
m_vdiff  db "a val file from another tokenizer than the data is refused", 0
m_veval  db "with eval=1 too", 0
m_vnoh   db "a val file with no hash goes with tokenizer.bin's data", 0
; gen= on the good checkpoint
%define G "bin\train.exe tiny run=restest_p gen=The gen_count=1 data=scratch\restest\"
run_gd   db G, "other.alt", 0
run_gm   db G, "mix?.alt", 0
run_gv   db G, "*.tok val=scratch\restest\otherv.alt", 0
m_gmix   db "gen= runs on a data set of two tokenizers", 0
m_gval   db "and with a val file from another one", 0
run_gt   db G, "*.tok tok=scratch\restest\other.bin", 0
run_ge   db G, "other.alt eval=1 val=scratch\restest\otherv.alt", 0
tokbin   db "datasets\tokenizer.bin", 0
otherbin db "scratch\restest\other.bin", 0
m_gen1   db "gen= doesn't care which tokenizer the data is from", 0
m_gen2   db "gen= with another tok= than the checkpoint's is refused", 0
m_gen3   db "eval=1 still goes by the data", 0
; five steps with targets and then none: stops at step 6 with 5's save just made
run_z    db "bin\train.exe tiny run=restest_z data=scratch\restest\five.chat save_every=5 save_bg=1", 0
pat_z    db "checkpoints\restest_z\*.ckpt", 0
log_z    db "logs\restest_z.log", 0
five     db "scratch\restest\five.chat", 0
s_bgline db "s, in the background)", 0
s_good5  db "the last good checkpoint is step 5", 0
s_none   db "this run has no checkpoint yet", 0
m_val1   db "the val file in another letter case is still left out", 0
m_val2   db "with forward slashes", 0
m_val3   db "by a path through ..", 0
m_valabs db "by its absolute path", 0
m_valok  db "another file as val stays apart", 0
align 8
refusals dq r_batch, 1, m_batch, r_short, 1, m_short, r_b2, 1, m_b2, r_b2b, 1, m_b2b
         dq r_b2ok, 2, m_b2ok, r_b2f32, 2, m_b2f32, r_val1, 1, m_val1, r_val2, 1, m_val2
         dq r_val3, 1, m_val3, r_valok, 2, m_valok
         dq r_b1, 1, m_b1, r_b1ok, 2, m_b1ok, r_b1f32, 2, m_b1f32, r_mb, 1, m_mb
         dq r_mbok, 2, m_mbok, r_mbf32, 2, m_mbf32, r_mboff, 2, m_mboff, 0
pat_j    db "checkpoints\restest_j\*.ckpt", 0
; resumes of the good checkpoint (step 5) with something off about it
run_pm   db "bin\train.exe tiny run=restest_p data=scratch\restest\*.tok stop_at=6 muon=1", 0
run_po   db "bin\train.exe tiny run=restest_p data=scratch\restest\other.alt stop_at=6 val=scratch\restest\otherv.alt", 0
run_pf   db "bin\train.exe tiny run=restest_p data=scratch\restest\other.alt stop_at=6 forcetok=1 val=scratch\restest\otherv.alt", 0
run_pi   db "bin\train.exe tiny run=restest_o data=scratch\restest\*.tok stop_at=1 init=scratch\restest\bad.ckpt", 0
pat_o    db "checkpoints\restest_o\*.ckpt", 0
other    db "scratch\restest\other.alt", 0
m_muon   db "muon=1 on a checkpoint written without it is refused", 0
m_tok1   db "a checkpoint naming another tokenizer is refused", 0
m_tok2   db "also as init=", 0
m_tok3   db "data from another tokenizer than the checkpoint's is refused, forcetok=1 or not", 0
m_tok4   db "one that names none is taken for datasets\tokenizer.bin's data", 0
m_tok5   db "and refused for any other", 0
m_tok6   db "unless forcetok=1", 0
; a chat file whose first 512 targets are all of its targets: with batch=1024 the
; step's second micro-batch has none, with batch=512 there's only the first
half     db "scratch\restest\half.chat", 0
%define Y "bin\train.exe tiny data=scratch\restest\half.chat stop_at=1 "
y_a      db Y, "run=restest_y1", 0
y_b      db Y, "run=restest_y2 batch=512", 0
y_c      db Y, "run=restest_y1 head_targets=1", 0
y_d      db Y, "run=restest_y2 batch=512 head_targets=1", 0
y_e      db Y, "run=restest_y1 head_targets=1 fp8=1 adam16=1 fp8_logits=1", 0
y_f      db Y, "run=restest_y2 batch=512 head_targets=1 fp8=1 adam16=1 fp8_logits=1", 0
pat_y1   db "checkpoints\restest_y1\*.ckpt", 0
pat_y2   db "checkpoints\restest_y2\*.ckpt", 0
end_y1   db "checkpoints\restest_y1\step_00000001.ckpt", 0
end_y2   db "checkpoints\restest_y2\step_00000001.ckpt", 0
m_empty  db "a micro-batch with no target changes nothing: same weights, m and v as without it", 0
align 8
empties  dq y_a, y_b, y_c, y_d, y_e, y_f, 0

align 16
c_abs    dd 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff
c_five   dd 5.0
c_rel    dd 1.0e-5
c_floor  dd 1.0e-30
run_w    db "bin\train.exe tiny run=restest_w data=scratch\restest\*.tok fp8=1 adam16=1 fp8_logits=1", 0
run_x1   db "bin\train.exe tiny run=restest_x data=scratch\restest\*.tok stop_at=23 fp8=1 adam16=1 fp8_logits=1", 0
run_x2   db "bin\train.exe tiny run=restest_x data=scratch\restest\*.tok fp8=1 adam16=1 fp8_logits=1", 0
pat_w    db "checkpoints\restest_w\*.ckpt", 0
pat_x    db "checkpoints\restest_x\*.ckpt", 0
log_w    db "logs\restest_w.log", 0
log_x    db "logs\restest_x.log", 0
mid_x    db "checkpoints\restest_x\step_00000023.ckpt", 0
end_w    db "checkpoints\restest_w\step_00000040.ckpt", 0
end_x    db "checkpoints\restest_x\step_00000040.ckpt", 0
run_y    db "bin\train.exe tiny run=restest_y data=scratch\restest\*.tok fp8=1 adam16=1 fp8_logits=1 recompute=1 streams=2", 0
pat_y    db "checkpoints\restest_y\*.ckpt", 0
log_y    db "logs\restest_y.log", 0
end_y    db "checkpoints\restest_y\step_00000040.ckpt", 0
m_rlow   db "and with recompute=1 on two streams, the same bytes again", 0
align 8
; a round: straight run, stopped run, resumed run, their checkpoint patterns and
; logs, the stopped run's checkpoint, and the two final ones
set_bf   dq run_a, run_b1, run_b2, pat_a, pat_b, log_a, log_b, mid_b, end_a, end_b
set_low  dq run_w, run_x1, run_x2, pat_w, pat_x, log_w, log_x, mid_x, end_w, end_x
set_fp8  dq run_c, run_d1, run_d2, pat_c, pat_d, log_c, log_d, mid_d, end_c, end_d
set_muon dq run_e, run_f1, run_f2, pat_e, pat_f, log_e, log_f, mid_f, end_e, end_f

section .bss
alignb 8
si_      resb 104               ; STARTUPINFOA
pi_      resb 24                ; PROCESS_INFORMATION
cmd      resb 512
acmd     resb 512
hashat   resq 1
code     resd 1
extra    resq 1                 ; the key=value from our own command line
fa       resq 1
fb       resq 1
sza      resq 1
npar     resq 1
fh       resq 1
namebuf  resb 256

section .text

global start
start:
    sub rsp, 40
    call lib_init
    cmp qword [argc], 2
    jb .noextra
    mov rax, [argv+8]
    mov [extra], rax
.noextra:
    call parts
    say "bf16", 13, 10
    lea rcx, [set_bf]
    call round
    say "fp8=1 adam16=1", 13, 10
    lea rcx, [set_fp8]
    call round
    say "muon=1", 13, 10
    lea rcx, [set_muon]
    call round
    say "recompute=1", 13, 10
    call recomputed
    say "fp8=1 adam16=1 fp8_logits=1", 13, 10
    lea rcx, [set_low]
    call round
    call written
    lea rcx, [pat_y]
    call wipe
    lea rcx, [log_y]
    call file_delete
    lea rcx, [run_y]
    call run
    test eax, eax
    check z, "straight run with recompute=1 streams=2"
    lea rcx, [end_w]
    lea rdx, [end_y]
    lea r8, [m_rlow]
    call same
    say "long_ctx=256 for the second half", 13, 10
    call phased
    say "init=", 13, 10
    call inited
    say "a run that stops being numbers", 13, 10
    call diverging
    say "a misspelled setting", 13, 10
    call misspelled
    say "the settings in the log", 13, 10
    call logged_set
    say "a number that isn't one", 13, 10
    call notnumbers
    say "the guard, part by part", 13, 10
    call gnorm_only
    call v_only
    call loss_only
    say "a cfg line without '='", 13, 10
    call no_equals
    say "save_bg=1", 13, 10
    call background
    say "refused at the start", 13, 10
    call settings
    say "resumes that are refused", 13, 10
    call mismatched
    say "a micro-batch without targets", 13, 10
    call emptied
    say "gen= goes by tok=", 13, 10
    call sampling
    say "a data set of two tokenizers", 13, 10
    call mixed
    say "a data file with no hash", 13, 10
    call hashless
    say "a val file from another tokenizer", 13, 10
    call valtok
    say "stopping with a background save just made", 13, 10
    call lastgood
    jmp t_done

background:
    push rbx
    sub rsp, 32
    lea rbx, [bgruns]
.r:
    cmp qword [rbx], 0
    je .ran
    mov rcx, [rbx+8]
    call wipe
    mov rcx, [rbx]
    call run
    test eax, eax
    check z, "40 steps saving every 3"
    add rbx, 16
    jmp .r
.ran:
    lea rbx, [bgsame]
.c:
    cmp qword [rbx], 0
    je .stop
    mov rcx, [rbx]
    mov rdx, [rbx+8]
    lea r8, [m_bg]
    call same
    add rbx, 16
    jmp .c
.stop:
    lea rcx, [pat_m]
    call wipe
    lea rcx, [run_m1]
    call run
    cmp eax, 2
    check e, "stopped with a save in flight, exit 2"
    lea rcx, [mid_m]
    call file_exists
    test eax, eax
    check nz, "the last one is there"
    lea rcx, [old_m]
    call file_exists
    test eax, eax
    check z, "keep=2 pruned the older ones"
    lea rcx, [run_m2]
    call run
    test eax, eax
    check z, "resumed"
    lea rcx, [end_a]
    lea rdx, [end_m]
    lea r8, [m_mend]
    call same
    add rsp, 32
    pop rbx
    ret

; the same command twice: stops with 5 where the long phase starts, then finishes
phased:
    sub rsp, 40
    lea rcx, [pat_h]
    call wipe
    lea rcx, [log_h]
    call file_delete
    lea rcx, [before_h]
    call file_delete
    lea rcx, [run_h]
    call run
    cmp eax, 5
    check e, "first run stops where the phase starts and exits with 5"
    lea rcx, [before_h]
    call file_exists
    test eax, eax
    check nz, "and keeps a copy of where the short ctx ended"
    lea rcx, [run_h]
    call run
    test eax, eax
    check z, "second run finishes at the long ctx"
    lea rcx, [end_h]
    call file_exists
    test eax, eax
    check nz, "with its final checkpoint"
    lea rcx, [before_h]
    mov edx, 20
    mov r8d, 128
    lea r9, [m_stepa]
    call stepctx
    lea rcx, [end_h]
    mov edx, 40
    mov r8d, 256
    lea r9, [m_stepb]
    call stepctx
    add rsp, 40
    ret

; init=: one step at lr 0 from the straight run's end. the weights have to come
; over untouched, and adam has to start from nothing: after its first step
; m = (1-b1) g and v = (1-b2) g^2, so v = 5 m^2 (beta1 0.9, beta2 0.95). any m or v
; carried over breaks that
inited:
    push rsi
    push rdi
    sub rsp, 40
    lea rcx, [pat_i]
    call wipe
    lea rcx, [log_i]
    call file_delete
    lea rcx, [run_i]
    call run
    cmp eax, 2
    check e, "one step from another run's weights"
    lea rcx, [end_a]
    call file_read_all
    mov rsi, rax
    mov [sza], rdx
    lea rcx, [end_i]
    call file_read_all
    mov rdi, rax
    test rax, rax
    jz .none
    cmp rdx, [sza]
    jne .none
    cmp qword [rdi+CK_STEP], 1
    check e, "the step count starts over"
    mov rax, [sza]
    sub rax, CK_SIZE
    xor edx, edx
    mov ecx, 12                 ; f32 weights, m, v
    div rcx
    mov [npar], rax
    mov r8, rax                 ; params
    push rsi
    push rdi
    add rsi, CK_SIZE
    add rdi, CK_SIZE
    mov rcx, r8
    repe cmpsd
    pop rdi
    pop rsi
    check e, "the weights are the other run's, bit for bit"
    mov r8, [npar]
    lea rdi, [rdi+CK_SIZE]
    lea rsi, [rdi+r8*4]         ; m
    lea rdi, [rsi+r8*4]         ; v
    xor ecx, ecx
    xor r9d, r9d                ; off
    xor r10d, r10d              ; m not 0
.e:
    vmovss xmm0, [rsi+rcx*4]
    vxorps xmm2, xmm2, xmm2
    vucomiss xmm0, xmm2
    je .z
    inc r10
.z:
    vmulss xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, [c_five]
    vmovss xmm1, [rdi+rcx*4]
    vsubss xmm0, xmm0, xmm1
    vandps xmm0, xmm0, [c_abs]
    vmulss xmm1, xmm1, [c_rel]
    vaddss xmm1, xmm1, [c_floor]
    vcomiss xmm1, xmm0
    ja .ok                      ; a nan counts as off
    inc r9
.ok:
    inc rcx
    cmp rcx, r8
    jb .e
    test r10, r10
    setnz al
    test r9, r9
    setz cl
    and cl, al
    movzx ecx, cl
    lea rdx, [m_reset]
    call t_ok
    jmp .out
.none:
    xor ecx, ecx
    lea rdx, [m_noi]
    call t_ok
.out:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; 5 good steps, then an lr that's inf in f32. without the two guards the run goes
; on and, with keep=1, the nan checkpoint is all that's left
diverging:
    sub rsp, 40
    lea rcx, [pat_n]
    call wipe
    lea rcx, [log_n]
    call file_delete
    lea rcx, [run_n1]
    call run
    cmp eax, 2
    check e, "5 good steps first"
    lea rcx, [end_n]
    lea rdx, [good_n]
    call file_copy
    ; loss and grad norm: the step after the bad update reads nan
    lea rcx, [run_n2]
    call run
    cmp eax, 6
    check e, "a nan loss stops the run with exit code 6"
    lea rcx, [log_n]
    lea rdx, [s_nanmsg]
    call logged
    check nz, "and the log says it was the loss or the gradient norm"
    lea rcx, [log_n]
    lea rdx, [s_good5]
    call logged
    check nz, "and that step 5 is the last good checkpoint"
    ; save_every=1: the save comes before any step could show a nan
    lea rcx, [run_n3]
    call run
    cmp eax, 6
    check e, "a save of bad weights is refused, exit code 6"
    lea rcx, [log_n]
    lea rdx, [s_badmsg]
    call logged
    check nz, "and the log says it was the weights"
    lea rcx, [end_n]
    lea rdx, [good_n]
    lea r8, [m_kept]
    call same
    lea rcx, [pat_n]
    call count
    cmp rax, 1
    check e, "and no other checkpoint was written (no tmp.ckpt left either)"
    ; the background writer has its own check
    lea rcx, [log_n]
    call file_delete
    lea rcx, [run_n4]
    call run
    cmp eax, 6
    check e, "save_bg=1: bad weights are refused too, exit code 6"
    lea rcx, [log_n]
    lea rdx, [s_badmsg]
    call logged
    check nz, "and the log says it was the weights"
    lea rcx, [end_n]
    lea rdx, [good_n]
    lea r8, [m_kept]
    call same
    lea rcx, [pat_n]
    call count
    cmp rax, 1
    check e, "and nothing else is on disk"
    add rsp, 40
    ret

misspelled:
    sub rsp, 40
    lea rcx, [log_k]
    call file_delete
    lea rcx, [run_k]
    call run
    cmp eax, 1
    check e, "lerning_rate=1 is refused"
    lea rcx, [log_k]
    call file_exists
    test eax, eax
    check z, "before the run so much as opens its log"
    add rsp, 40
    ret

logged_set:
    sub rsp, 40
    lea rcx, [pat_set]
    call wipe
    lea rcx, [log_set]
    call file_delete
    lea rcx, [run_set1]
    call run
    cmp eax, 2
    check e, "every kind of number and text gets through, exit 2"
    lea rcx, [set_1]
    lea rdx, [s_step1]
    lea r8, [m_set1]
    call then
    lea rcx, [run_set2]
    call run
    cmp eax, 2
    check e, "and on a resume"
    lea rcx, [set_2]
    lea rdx, [s_step2]
    lea r8, [m_set2]
    call then
    add rsp, 40
    ret

; rcx = a block of text, rdx = what comes after it, r8 = the check's name. both in
; log_set, in that order
then:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov rsi, rdx
    mov rdi, r8
    lea rcx, [log_set]
    call file_read_all
    mov rcx, rax
    mov r8, rbx
    call has
    test eax, eax
    jz .t
    add rcx, r10
    sub rdx, r10
    mov r8, rsi
    call has
.t:
    mov ecx, eax
    mov rdx, rdi
    call t_ok
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

notnumbers:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [tiny_cfg]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    lea rcx, [badnum]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call file_write
    mov rcx, [fh]
    lea rdx, [badn_add]
    mov r8d, BADNLEN
    call file_write
    mov rcx, [fh]
    call file_close
    lea rbx, [notnums]
.r:
    cmp qword [rbx], 0
    je .done
    lea rcx, [pat_bad]          ; whatever a failing build left behind
    call wipe
    lea rcx, [dir_bad]
    call RemoveDirectoryA
    lea rcx, [log_bad]
    call file_delete
    mov rcx, [rbx]
    call run
    xor esi, esi
    cmp eax, 1
    jne .t
    lea rcx, [log_bad]
    call file_exists
    test eax, eax
    jnz .t
    lea rcx, [dir_bad]
    call file_exists
    test eax, eax
    jnz .t
    mov esi, 1
.t:
    mov ecx, esi
    lea rdx, [m_nan]
    call t_ok
    test esi, esi
    jnz .next
    say "        "
    mov rcx, [rbx]
    call print_z
    say 13, 10
.next:
    add rbx, 8
    jmp .r
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; big final norm weights: the loss is about 9e8, and every gradient still fits an f32
; but the sum of their squares doesn't (4e8 to 7e8 give inf; 1e9 is nan already,
; which a check for nan alone would catch). clipping by an inf norm zeroes them,
; so the weights stay fine and the save's own check wouldn't notice
gnorm_only:
    sub rsp, 40
    mov rcx, -128               ; the last d_model weights
    xor edx, edx
    mov r8d, 128
    mov r9d, __?float32?__(5.0e8)
    call poisoned
    cmp eax, 6
    lea rdx, [m_gnorm]
    sete cl
    movzx ecx, cl
    call t_ok
    lea rcx, [log_p]
    lea rdx, [s_nanmsg]
    call logged
    check nz, "it was the report that caught it"
    call untouched
    add rsp, 40
    ret

; the last v of all. its own update is m / inf = 0, so the loss, the gradients and
; the weights all stay finite
v_only:
    sub rsp, 40
    mov rcx, -1
    mov edx, 2
    mov r8d, 1
    mov r9d, 0x7f800000
    call poisoned
    cmp eax, 6
    lea rdx, [m_vinf]
    sete cl
    movzx ecx, cl
    call t_ok
    lea rcx, [log_p]
    lea rdx, [s_badmsg]
    call logged
    check nz, "it was the save that caught it"
    call untouched
    add rsp, 40
    ret

; rcx = index from an array's end (negative), edx = which array (0 weights, 1 m,
; 2 v), r8d = how many floats, r9d = what they become. runs one step from the good
; checkpoint changed like that, eax = the exit code
poisoned:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rcx
    mov esi, edx
    mov edi, r8d
    mov r12d, r9d
    lea rcx, [s_dir_p]
    call make_dir
    lea rcx, [pat_p]
    call wipe
    lea rcx, [log_p]
    call file_delete
    lea rcx, [good_n]
    call file_read_all
    mov r13, rax
    mov [sza], rdx
    lea rax, [rdx-CK_SIZE]
    xor edx, edx
    mov ecx, 12
    div rcx                     ; rax = params
    inc esi
    imul rax, rsi
    add rax, rbx
    lea rax, [r13+rax*4+CK_SIZE]
.f:
    mov [rax], r12d
    add rax, 4
    dec edi
    jnz .f
    lea rcx, [bad_p]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, r13
    mov r8, [sza]
    call file_write
    mov rcx, [fh]
    call file_close
    lea rcx, [bad_p]
    lea rdx, [end_p]
    call file_copy
    lea rcx, [run_p]
    call run
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

untouched:
    sub rsp, 40
    lea rcx, [end_p]
    lea rdx, [bad_p]
    lea r8, [m_left]
    call same
    lea rcx, [pat_p]
    call count
    cmp rax, 1
    check e, "and it's the only one"
    add rsp, 40
    ret

; part 0 flagged as chat data, with no MASKBIT anywhere
loss_only:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [part0]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    or qword [rbx+TF_FLAGS], 1
    lea rcx, [none_q]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call file_write
    mov rcx, [fh]
    call file_close
    lea rcx, [pat_q]
    call wipe
    lea rcx, [log_q]
    call file_delete
    lea rcx, [run_q]
    call run
    cmp eax, 6
    check e, "a whole step without a target stops the run, exit code 6"
    lea rcx, [log_q]
    lea rdx, [s_notgt]
    call logged
    check nz, "and the log says there was no target"
    lea rcx, [log_q]
    lea rdx, [s_saved]
    call logged
    check z, "and nothing was saved"
    lea rcx, [log_q]
    lea rdx, [s_none]
    call logged
    check nz, "and that there's no checkpoint"
    add rsp, 40
    pop rsi
    pop rbx
    ret

; tiny.cfg with a "fp8 1" at the end. read the old way it would just train
no_equals:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [tiny_cfg]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    lea rcx, [noeq_cfg]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call file_write
    mov rcx, [fh]
    lea rdx, [noeq_add]
    mov r8d, NOEQLEN
    call file_write
    mov rcx, [fh]
    call file_close
    lea rcx, [log_k]
    call file_delete
    lea rcx, [run_l]
    call run
    cmp eax, 1
    check e, "it's refused"
    lea rcx, [log_k]
    call file_exists
    test eax, eax
    check z, "before the run opens its log"
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = a checkpoint, edx = its step, r8d = its ctx, r9 = the check's name
stepctx:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, edx
    mov esi, r8d
    mov rdi, r9
    call file_read_all
    xor ecx, ecx
    test rax, rax
    jz .t
    cmp [rax+CK_STEP], rbx
    jne .t
    cmp [rax+CK_T], rsi
    sete cl
.t:
    mov rdx, rdi
    call t_ok
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; what the bf16 round's straight run left behind: the tokenizer's hash in its
; checkpoint, and in its log the val loss of step 20 on step 20's own line
written:
    push rbx
    sub rsp, 32
    lea rcx, [part0]
    call file_read_all
    mov rbx, [rax+TF_HASH]
    lea rcx, [end_a]
    call file_read_all
    xor ecx, ecx
    test rbx, rbx
    jz .h
    cmp [rax+CK_TOKHASH], rbx
    sete cl
.h:
    lea rdx, [m_hash]
    call t_ok
    lea rcx, [log_a]
    call file_read_all
    mov rcx, rax
    lea r8, [s_at20]
    call has
    test eax, eax
    jz .bad
    add rcx, r10                ; the step 20 line onwards
    sub rdx, r10
    lea r8, [s_val]
    call has
    test eax, eax
    jz .bad
    cmp byte [rcx+r10+5], 'n'   ; val=nan: nothing validated yet when it was written
    setne cl
    movzx ecx, cl
    jmp .v
.bad:
    xor ecx, ecx
.v:
    lea rdx, [m_logval]
    call t_ok
    add rsp, 32
    pop rbx
    ret

settings:
    push rbx
    push rsi
    sub rsp, 40
    lea rbx, [refusals]
.r:
    lea rcx, [pat_j]            ; each one starts fresh, no other guard gets a say
    call wipe
    cmp qword [rbx], 0
    je .abs
    mov rcx, [rbx]
    call run
    cmp rax, [rbx+8]
    sete cl
    movzx ecx, cl
    mov rdx, [rbx+16]
    call t_ok
    add rbx, 24
    jmp .r
.abs:
    lea rcx, [acmd]
    lea rdx, [absa]
    call fmt_str
    mov rbx, rax
    mov ecx, 256
    mov rdx, rax
    call GetCurrentDirectoryA
    lea rcx, [rbx+rax]
    lea rdx, [absb]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [acmd]
    call run
    cmp eax, 1
    sete cl
    movzx ecx, cl
    lea rdx, [m_valabs]
    call t_ok
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = what CK_TOKHASH says. a copy of the good checkpoint like that, as bad.ckpt
; and as restest_p's only one
headed:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    lea rcx, [pat_p]
    call wipe
    lea rcx, [good_n]
    call file_read_all
    mov [rax+CK_TOKHASH], rbx
    mov rsi, rax
    mov [sza], rdx
    lea rcx, [bad_p]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rsi
    mov r8, [sza]
    call file_write
    mov rcx, [fh]
    call file_close
    lea rcx, [bad_p]
    lea rdx, [end_p]
    call file_copy
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = command, edx = its exit code, r8 = the check's name
exits:
    push rbx
    push rsi
    sub rsp, 40
    mov ebx, edx
    mov rsi, r8
    call run
    cmp eax, ebx
    sete cl
    movzx ecx, cl
    mov rdx, rsi
    call t_ok
    add rsp, 40
    pop rsi
    pop rbx
    ret

%macro exits_with 3
    lea rcx, [%1]
    mov edx, %2
    lea r8, [%3]
    call exits
%endmacro

mismatched:
    push rbx
    push rsi
    sub rsp, 40
    ; part 0 again, as if another tokenizer had made it
    lea rcx, [part0]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    mov rax, [rbx+TF_HASH]
    mov [hashat], rax
    xor qword [rbx+TF_HASH], 1
    lea rcx, [other]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call file_write
    mov rcx, [fh]
    call file_close
    lea rcx, [other]
    lea rdx, [otherv]
    call file_copy

    mov rcx, [hashat]
    call headed
    exits_with run_pm, 1, m_muon
    call untouched
    mov rcx, [hashat]
    call headed
    exits_with run_po, 1, m_tok3
    mov rcx, [hashat]
    call headed
    exits_with run_pf, 1, m_tok3
    mov rcx, [hashat]
    xor rcx, 2
    call headed
    exits_with run_p, 1, m_tok1
    lea rcx, [pat_o]
    call wipe
    exits_with run_pi, 1, m_tok2
    xor ecx, ecx
    call headed
    exits_with run_po, 1, m_tok5
    xor ecx, ecx
    call headed
    exits_with run_p, 2, m_tok4
    xor ecx, ecx
    call headed
    exits_with run_pf, 2, m_tok6
    add rsp, 40
    pop rsi
    pop rbx
    ret

; pairs of one step runs, with and without the empty second micro-batch
emptied:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rcx, [part0]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    or qword [rbx+TF_FLAGS], 1
    mov ecx, 1
.m:
    or word [rbx+rcx*2+TF_SIZE], 0x8000
    inc ecx
    cmp ecx, 512
    jbe .m
    lea rcx, [half]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call file_write
    mov rcx, [fh]
    call file_close
    lea rbx, [empties]
.p:
    cmp qword [rbx], 0
    je .done
    lea rcx, [pat_y1]
    call wipe
    lea rcx, [pat_y2]
    call wipe
    mov rcx, [rbx]
    call run
    cmp eax, 2
    check e, "one step with an empty micro-batch"
    mov rcx, [rbx+8]
    call run
    cmp eax, 2
    check e, "one step without it"
    ; the headers differ (tokens seen, data position), the arrays mustn't
    lea rcx, [end_y1]
    call file_read_all
    mov rsi, rax
    mov [sza], rdx
    lea rcx, [end_y2]
    call file_read_all
    xor ecx, ecx
    test rsi, rsi
    jz .t
    test rax, rax
    jz .t
    cmp rdx, [sza]
    jne .t
    lea rdi, [rax+CK_SIZE]
    add rsi, CK_SIZE
    lea rcx, [rdx-CK_SIZE]
    repe cmpsb
    sete cl
    movzx ecx, cl
.t:
    lea rdx, [m_empty]
    call t_ok
    add rbx, 16
    jmp .p
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; after mismatched, which left other.alt behind
sampling:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [tokbin]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    xor qword [rbx+TKH_HASH], 1
    lea rcx, [otherbin]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call file_write
    mov rcx, [fh]
    call file_close
    mov rcx, [hashat]
    call headed
    exits_with run_gd, 0, m_gen1
    mov rcx, [hashat]
    call headed
    exits_with run_gt, 1, m_gen2
    mov rcx, [hashat]
    call headed
    exits_with run_ge, 1, m_gen3
    add rsp, 40
    pop rsi
    pop rbx
    ret

mixed:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [part0]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
%macro put 1
    lea rcx, [%1]
    mov rdx, rbx
    mov r8, rsi
    call dump
%endmacro
    put mix_a
    put old_a
    xor qword [rbx+TF_HASH], 1
    put mix_b
    put mixo_b
    mov qword [rbx+TF_HASH], 0
    put mixo_a
    put old_b
    lea rcx, [pat_j]            ; a checkpoint left behind would be refused on its own
    call wipe
    exits_with r_mix, 1, m_mix
    lea rcx, [pat_j]
    call wipe
    exits_with r_mixold, 1, m_mixold
    lea rcx, [pat_j]
    call wipe
    exits_with r_old, 2, m_oldok
    mov rcx, [hashat]
    call headed
    exits_with run_gm, 0, m_gmix
    mov rcx, [hashat]
    call headed
    exits_with run_gv, 0, m_gval
    add rsp, 40
    pop rsi
    pop rbx
    ret

hashless:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [part0]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    mov qword [rbx+TF_HASH], 0
    put noh
    lea rcx, [pat_j]
    call wipe
    exits_with r_noh1, 2, m_noh1
    exits_with r_noh2, 2, m_noh2
    lea rcx, [end_j]
    call file_read_all
    xor ecx, ecx
    test rax, rax
    jz .h
    mov rbx, [hashat]
    cmp [rax+CK_TOKHASH], rbx
    sete cl
.h:
    lea rdx, [m_nohh]
    call t_ok
    mov rcx, [hashat]
    call headed
    exits_with r_nohp, 2, m_nohn
    xor ecx, ecx
    call headed
    exits_with r_nohp, 2, m_nohu
    add rsp, 40
    pop rsi
    pop rbx
    ret

; after mismatched and hashless, which left the two val files
valtok:
    sub rsp, 40
    lea rcx, [pat_j]
    call wipe
    exits_with r_vdiff, 1, m_vdiff
    lea rcx, [pat_j]
    call wipe
    exits_with r_veval, 1, m_veval
    lea rcx, [pat_j]
    call wipe
    exits_with r_vnoh, 2, m_vnoh
    add rsp, 40
    ret

; rcx = path, rdx = bytes, r8 = how many
dump:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rdx
    mov rsi, r8
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call file_write
    mov rcx, [fh]
    call file_close
    add rsp, 40
    pop rsi
    pop rbx
    ret

; a tiny step is 8 rows of 128, so tokens 1..5120 are exactly five steps
lastgood:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [part0]
    call file_read_all
    mov rbx, rax
    mov rsi, rdx
    or qword [rbx+TF_FLAGS], 1
    mov ecx, 1
.m:
    or word [rbx+rcx*2+TF_SIZE], 0x8000
    inc ecx
    cmp ecx, 5120
    jbe .m
    lea rcx, [five]
    mov rdx, rbx
    mov r8, rsi
    call dump
    lea rcx, [pat_z]
    call wipe
    lea rcx, [log_z]
    call file_delete
    lea rcx, [run_z]
    call run
    cmp eax, 6
    check e, "five steps, then one without targets"
    lea rcx, [log_z]
    lea rdx, [s_bgline]
    call logged
    check nz, "step 5's background save landed"
    lea rcx, [log_z]
    lea rdx, [s_good5]
    call logged
    check nz, "and the stop names it as the last good checkpoint"
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = a log, rdx = text. zf clear if it's in there
logged:
    push rbx
    sub rsp, 32
    mov rbx, rdx
    call file_read_all
    mov rcx, rax
    mov r8, rbx
    call has
    test eax, eax
    add rsp, 32                 ; add would clobber zf
    pop rbx
    test eax, eax
    ret

; rcx = pattern. rax = how many files match
count:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov ecx, 1 << 16
    call mem_alloc
    mov rcx, rbx
    mov rdx, rax
    mov r8d, 1 << 16
    call file_find
    add rsp, 32
    pop rbx
    ret

; a straight recompute=1 run against the fp8 round's straight run
recomputed:
    sub rsp, 40
    lea rcx, [pat_g]
    call wipe
    lea rcx, [log_g]
    call file_delete
    lea rcx, [run_g]
    call run
    test eax, eax
    check z, "straight run with recompute=1"
    lea rcx, [end_c]
    lea rdx, [end_g]
    lea r8, [m_recomp]
    call same
    add rsp, 40
    ret

section .rdata
m_same db "both end on the same weights, adam state, step, data position and rng, bit for bit", 0
s_from db "start step=23", 13, 10, 0
section .text

; rcx = a set (see set_bf)
round:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    ; start clean
    mov rcx, [rbx+24]
    call wipe
    mov rcx, [rbx+32]
    call wipe
    mov rcx, [rbx+40]
    call file_delete
    mov rcx, [rbx+48]
    call file_delete

    mov rcx, [rbx]
    call run
    test eax, eax
    check z, "straight run, 40 steps"
    mov rcx, [rbx+8]
    call run
    cmp eax, 2
    check e, "stopped run, saves at step 23 and exits with 2"
    mov rcx, [rbx+56]
    call file_exists
    test eax, eax
    check nz, "its checkpoint is there"
    mov rcx, [rbx+16]
    call run
    test eax, eax
    check z, "resumed run, from 23 to 40"
    ; a run that started over would end on the same bytes too
    mov rcx, [rbx+48]
    call file_read_all
    mov rcx, rax
    lea r8, [s_from]
    call has
    test eax, eax
    check nz, "and it really started at 23 (its log says so)"

    mov rcx, [rbx+64]
    mov rdx, [rbx+72]
    lea r8, [m_same]
    call same
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx, rdx = two checkpoints, r8 = the check's name. same bytes, apart from the
; wall clock time in the header
same:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, r8
    mov rsi, rdx
    call file_read_all
    mov [fa], rax
    mov [sza], rdx
    mov rcx, rsi
    call file_read_all
    mov [fb], rax
    xor ecx, ecx
    cmp rdx, [sza]
    jne .diff
    test rdx, rdx
    jz .diff
    mov rsi, [fa]
    mov rdi, [fb]
    mov qword [rsi+CK_ELAPSED], 0
    mov qword [rdi+CK_ELAPSED], 0
    mov rcx, rdx
    repe cmpsb
    sete cl
.diff:
    movzx ecx, cl
    mov rdx, rbx
    call t_ok
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; scratch\restest\part_{0,1,2}.tok: the header and first PARTTOK tokens of
; shards 0, 1, 2, with the token count patched to match
parts:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rcx, [s_scr]
    call make_dir
    lea rcx, [s_dir]
    call make_dir
    mov ecx, 65536
    call mem_alloc
    mov rsi, rax
    lea rbx, [namebuf]
    xor edi, edi
.f:
    ; copy the names and bump the digit
    mov rcx, rbx
    lea rdx, [src]
    call fmt_str
    mov byte [rax], 0
    add [rax-5], dil            ; shard_0000N.tok
    lea rcx, [rbx+128]
    lea rdx, [dst]
    call fmt_str
    mov byte [rax], 0
    add [rax-5], dil            ; part_N.tok
    mov rcx, rbx
    call file_open
    mov [fh], rax
    mov rcx, rax
    mov rdx, rsi
    mov r8d, TF_SIZE + PARTTOK * 2
    call file_read
    mov rcx, [fh]
    call file_close
    mov qword [rsi+TF_NTOK], PARTTOK
    lea rcx, [rbx+128]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rsi
    mov r8d, TF_SIZE + PARTTOK * 2
    call file_write
    mov rcx, [fh]
    call file_close
    inc edi
    cmp edi, 3
    jb .f
    mov rcx, rsi
    call mem_free
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = text, rdx = its length, r8 = zero-terminated literal. eax = 1 if it's in there
has:
    xor r10d, r10d              ; where it might start
.at:
    xor r11d, r11d
.c:
    movzx eax, byte [r8+r11]
    test eax, eax
    jz .yes
    lea r9, [r10+r11]
    cmp r9, rdx
    jae .no
    cmp al, [rcx+r9]
    jne .next
    inc r11
    jmp .c
.next:
    inc r10
    jmp .at
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; rcx = pattern. deletes whatever matches
wipe:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov ecx, 1 << 16
    call mem_alloc
    mov rbx, rax
    mov rcx, rsi
    mov rdx, rbx
    mov r8d, 1 << 16
    call file_find
    mov rsi, rdx
    mov rdi, rax
.d:
    test rdi, rdi
    jz .done
    mov rcx, [rsi]
    call file_delete
    add rsi, 8
    dec rdi
    jmp .d
.done:
    mov rcx, rbx
    call mem_free
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = command line. runs it in a hidden console, eax = its exit code
; (999 if it didn't finish within two minutes)
run:
    push rbx
    sub rsp, 80
    mov rdx, rcx
    lea rcx, [cmd]
    call fmt_str                ; CreateProcess wants a writable copy
    cmp qword [extra], 0
    je .plain
    mov byte [rax], ' '
    lea rcx, [rax+1]
    mov rdx, [extra]
    call fmt_str
.plain:
    mov byte [rax], 0
    mov dword [si_], 104
    xor ecx, ecx
    lea rdx, [cmd]
    xor r8d, r8d
    xor r9d, r9d
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0x08000000  ; CREATE_NO_WINDOW
    mov qword [rsp+48], 0
    mov qword [rsp+56], 0
    lea rax, [si_]
    mov [rsp+64], rax
    lea rax, [pi_]
    mov [rsp+72], rax
    call CreateProcessA
    test eax, eax
    jz .fail
    mov rcx, [pi_+8]
    call CloseHandle
    mov rbx, [pi_]
    mov rcx, rbx
    mov edx, 120000
    call WaitForSingleObject
    test eax, eax
    jz .ok
    mov rcx, rbx
    mov edx, 999
    call TerminateProcess
    mov rcx, rbx
    mov edx, -1
    call WaitForSingleObject
.ok:
    mov rcx, rbx
    lea rdx, [code]
    call GetExitCodeProcess
    mov rcx, rbx
    call CloseHandle
    mov eax, [code]
    add rsp, 80
    pop rbx
    ret
.fail:
    lea rcx, [e_spawn]
    call fatal
