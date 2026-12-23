"""Refresh everything: download what is missing, then rewrite data/matches.txt."""
from dataset import convert, fetch

if __name__ == "__main__":
    fetch.main()
    convert.main()
