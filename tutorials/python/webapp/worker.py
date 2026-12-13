#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fields2Cover 规划子进程
=======================
由 app.py 通过 subprocess 调用。分步规划 + 出图在独立进程中执行:
若 Fields2Cover 内部的 C++ 路由库在特定"地块 + 参数"组合下 abort(),
只会杀死本子进程, 不会拖垮 Flask 服务器。

实际规划逻辑在 app.plan_field()(与绘图函数一起位于 app.py)。
输入:  stdin  ←  JSON 配置
输出:  stdout ←  JSON 结果(成功或失败); 退出码 0/1
"""

import json
import sys

from app import plan_field


def main():
    cfg = json.loads(sys.stdin.read())
    try:
        result = plan_field(cfg)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as e:
        import traceback
        sys.stderr.write(traceback.format_exc())
        print(json.dumps({
            "success": False,
            "error": f"{type(e).__name__}: {e}",
        }, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
