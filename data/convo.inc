; one conversation from a teacher model, see convo.asm. distill has one of these per thread
MAXMSG    equ 64
MAXKEYS   equ 8
FACTLEN   equ 32

CV_TEXT   equ 0                 ; what the teacher wrote, 0 terminated
CV_CLEAN  equ 8                 ; buffer: the messages' text back to back
CV_LOW    equ 16                ; buffer: the same in lower case, for searching
CV_N      equ 24                ; messages
CV_BYTES  equ 32                ; text in them
CV_WORDS  equ 40                ; words in the assistant's
CV_HASH   equ 48                ; of the first question and answer
CV_TURNS  equ 56                ; how many messages the user was supposed to write
CV_SRC    equ 64                ; the background text it got, 0 terminated, empty if there wasn't any
CV_SLOW   equ 72                ; buffer: that in lower case
CV_SLEN   equ 80
CV_GIVEN  equ 88                ; the detail it was told to plant, 0 terminated, FACTLEN with the 0
CV_WHY    equ 96                ; the words that got it dropped, or 0
CV_WLEN   equ 104
CV_FACT   equ 112               ; the detail in lower case
CV_FLEN   equ CV_FACT + FACTLEN
CV_KEYS   equ CV_FLEN + 8       ; hashes of the detail and the names in it, to keep them from piling up
CV_NKEY   equ CV_KEYS + MAXKEYS * 8
CV_OFF    equ CV_NKEY + 8       ; u32 per message
CV_LEN    equ CV_OFF + MAXMSG * 4
CV_ROLE   equ CV_LEN + MAXMSG * 4       ; u8, ROLE_USER or ROLE_ASSIST
CV_SIZE   equ CV_ROLE + MAXMSG

; what became of it
C_OK      equ 0
C_CUT     equ 1                 ; ran into the token limit
C_SHAPE   equ 2                 ; turns that don't alternate user ... assistant, lines that aren't messages, or no end
C_EMPTY   equ 3
C_LONG    equ 4
C_CHARS   equ 5                 ; emoji, broken or foreign characters
C_LEAK    equ 6                 ; a phrase from drop.txt
C_COPY    equ 7                 ; four words in a row out of the instructions
C_SOURCE  equ 8                 ; the user knows things that are only in the background text
C_CLAIM   equ 9                 ; "you mentioned ..." when nobody did
C_DETAIL  equ 10                ; the planted detail isn't asked for later, or the answer doesn't have it
C_REPEAT  equ 11                ; the same message twice, or a chat we have already
C_SAME    equ 12                ; a name or detail that's in enough of them already
C_N       equ 13
