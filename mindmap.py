def convert_to_mindmap(markdown_text):
    lines = markdown_text.split('\n')
    tree = ""
    indent_level = 0

    for line in lines:
        if line.strip() == "":
            continue
        if line.startswith('-'):
            tree += "  " * indent_level + f"• {line.lstrip('- ').strip()}\n"
        elif line.startswith('#'):
            level = line.count('#')
            indent_level = level
            tree += "  " * (level - 1) + f"📌 {line.lstrip('# ').strip()}\n"
        else:
            tree += "  " * indent_level + f"• {line.strip()}\n"
    return tree
