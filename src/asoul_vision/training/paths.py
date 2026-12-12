"""Resolve reviewed selections only after parsing the dataset argument."""


def parse_selection(parser):
    args = parser.parse_args()
    if args.selection is None:
        args.selection = args.dataset / "splits/selection.json"
    return args
