"""Walk an invocation's argument boundaries without parsing, converting values or running callbacks."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click


def options(command):
    return {
        name: param
        for param in command.params
        if isinstance(param, click.Option)
        for name in (*param.opts, *param.secondary_opts)
    }


def option_spans(command, argv):
    """Yield (option or None, original words, values) using registered arities, even for flag-shaped values.

    Start at the root for a full invocation (without the console script), or at a leaf for its options.
    Unknown words stay separate so an invalid invocation can still request JSON diagnostics. Click, not this
    walk, validates the invocation. A leaf's separator and the remaining operands form one opaque span.
    """
    declared = options(command)
    index = 0
    while index < len(argv):
        start = index
        word = argv[index]
        index += 1
        if word == "--":
            if not isinstance(command, click.Group) or index == len(argv) or argv[index] not in command.commands:
                yield None, list(argv[start:]), []
                return
            # A group separator protects just the command name. Its child handles its own options.
            yield None, ["--"], []
            start = index
            word = argv[index]
            index += 1
        name, equal, attached = word.partition("=")
        param = declared.get(name)
        values = []
        if param is not None and not (param.is_flag or param.count):
            if equal:
                values.append(attached)
            index = min(index + param.nargs - len(values), len(argv))
            values.extend(argv[start + 1 : index])
        elif isinstance(command, click.Group) and word in command.commands:
            command = command.commands[word]
            declared = options(command)
        yield param, list(argv[start:index]), values
