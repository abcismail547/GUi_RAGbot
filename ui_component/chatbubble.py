# ui_component/chatbubble.py

import html

def get_chat_bubble_html(message: str, color: str, role: str) -> str:
    """
    Returns an HTML chat bubble string based on message, bubble color, and role (user or llm).

    Args:
        message (str): The message text.
        color (str): Background color (hex or CSS color name).
        role (str): 'user' or 'llm'.

    Returns:
        str: HTML string for rendering in QTextEdit.
    """
    escaped_msg = html.escape(message).replace('\n', '<br>')

    if role == "user":
        alignment = "right"
        corner = "border-bottom-right-radius: 4px;"
        sender = "You"
        float_dir = "float: right;"
        avatar_url = "assets/user.png"
        text_color = "#202020"
    else: 
        alignment = "left"
        corner = "border-bottom-left-radius: 4px;"
        sender = "Assistant"
        float_dir = "float: left;"
        avatar_url = "assets/robot.png"
        text_color = "#D84F00"

    return f"""
<div style="clear: both; overflow: hidden; margin: 10px 0; display: flex; justify-content: {'flex-end' if role == 'user' else 'flex-start'}; align-items: flex-start;">
    {f'<img src="{avatar_url}" width="36" height="36" style="border-radius: 50%; border: 2px solid #ddd; background-color: white; margin-right: 10px;">' if role == 'llm' else ''}
    
    <div style="
        max-width: 70%;
        padding: 12px 16px;
        background-color: {color};
        color: {text_color};
        border-radius: 30px;
        {corner}
        font-size: 14px;
        line-height: 1.5;
        word-wrap: break-word;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    ">
        <div style="font-weight: bold; margin-bottom: 4px;">{sender}</div>
        {escaped_msg}
    </div>

    {f'<img src="{avatar_url}" width="36" height="36" style="border-radius: 50%; border: 2px solid #ddd; background-color: white; margin-left: 10px;">' if role == 'user' else ''}
</div>
"""




