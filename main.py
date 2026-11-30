"""Command line:  python -m glosser "Watoto wanasoma vitabu."  [--json] [--file F] [-i]"""
import argparse
import json

from glosser import Glosser


def main():
    p = argparse.ArgumentParser(description="Interlinear glossing prototype")
    p.add_argument("text", nargs="?", help="sentence to gloss")
    p.add_argument("--file", help="gloss every line of a text file")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument("-i", "--interactive", action="store_true")
    args = p.parse_args()
    g = Glosser()

    def show(line):
        an = g.gloss(line)
        print(json.dumps(g.to_dict(an), ensure_ascii=False, indent=2) if args.json
              else g.interlinear(an))
        unk = [a.token for a in an if a.pos == "UNK"]
        if unk:
            print(f"\n[!] Not analysed (out of vocabulary): {', '.join(unk)}")
        print()

    if args.interactive:
        while True:
            try:
                line = input("sentence> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line:
                show(line)
    elif args.file:
        for line in open(args.file, encoding="utf-8"):
            if line.strip():
                show(line)
    elif args.text:
        show(args.text)
    else:
        p.print_help()


main()
