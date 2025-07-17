from PyQt5.QtWidgets import QDialog, QLabel, QVBoxLayout, QPushButton

def show_red_warning(parent, title, message):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout()

    label = QLabel(f'<span style="color:red; font-weight:bold;' 
                   f' font-size:13px;' 
                   f' line-height:1.4;">'
                   f'{message}</span>')
    layout.addWidget(label)

    ok_button = QPushButton("OK")
    ok_button.clicked.connect(dialog.accept)
    layout.addWidget(ok_button)

    dialog.setLayout(layout)
    dialog.exec_()  # Corrected - no space before exec_()