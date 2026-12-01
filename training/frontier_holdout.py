"""Opening families that neither new self-play labels nor replay positions may leak into."""
import gzip
import hashlib

from chess_ai.backtest import opening_board, repetition_key
from chess_ai.board import Board
from scripts.frontier_rating import ROOT, SUITES, books

# This is a future *strength* test, distinct from the two 3000-setting books.
NEW_NET_BOOK="c0907b7dc6ab8dd16c0b90c3631bfe9cb2eb08e551ab2bac0d384960f16becb5"
ROOT_COUNT=3024


def reserved_roots():
    roots={repetition_key(opening_board(seq)) for setting in SUITES for suite in books(setting).values() for _,seq in suite}
    raw=gzip.decompress((ROOT/"training/frontier-books/new-net.epd.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest()!=NEW_NET_BOOK: raise ValueError("changed new-network book")
    for epd in raw.decode().splitlines():
        key=repetition_key(Board.from_fen(epd+" 0 5"))
        if key in roots: raise ValueError("duplicate reserved opening")
        roots.add(key)
    if len(roots)!=ROOT_COUNT: raise ValueError("overlap or missing openings across strength tests")
    return roots
