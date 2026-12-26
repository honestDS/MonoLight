"""
应用包的轻量进程初始化入口。
导入包时配置 HTTPS 根证书和随包 SQLite 运行库。
"""

from app.https_certificates import initialize_https_certificates
from app.sqlite_runtime import initialize_sqlite_runtime

initialize_https_certificates()
initialize_sqlite_runtime()
