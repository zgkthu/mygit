"""
极简 Git「对象数据库」演示（与真实 Git 的 loose object 格式兼容）。

---------------------------------------------------------------------------
Git 把版本库拆成几块（本 demo 只覆盖其中一部分）
---------------------------------------------------------------------------
1. 对象库（object store，通常在 .git/objects/）
   保存不可变对象：blob / tree / commit（以及本 demo 未实现的 tag 等）。
   每个对象用「内容哈希」当主键，因此也叫内容寻址存储。

2. 引用（refs，.git/refs/...）
   可变指针：分支名、标签名等，文件里通常只存一个 40 位十六进制 OID，
   指向某个 commit（或 tag 对象等）。

3. HEAD（.git/HEAD）
   当前「检出位置」：要么直接存 detached OID，要么像本 demo 一样写成
   「ref: refs/heads/main」，表示跟随某分支。

---------------------------------------------------------------------------
对象在磁盘上的形态（loose object）
---------------------------------------------------------------------------
内存中的「原始对象」= 头部 + 正文：
  头部： "<类型> <正文字节数>\\0"   例如： b"blob 12\\0"
  正文： 对 blob 就是文件原始字节；对 tree/commit 有各自格式。
对整个「原始对象」做 SHA-1，得到 40 位十六进制字符串，称为 OID（对象 id）。
再把「原始对象」zlib 压缩，写入：
  .git/objects/<OID 前 2 位>/<OID 剩余 38 位>
这就是 `git cat-file` / `git hash-object` 所理解的那一层。

---------------------------------------------------------------------------
与真实 Git 的差异（有意缩小范围）
---------------------------------------------------------------------------
- 未实现 packfile、索引、工作区状态、merge、tag 对象等。
- tree 仅演示「单层目录」；子目录需递归 tree（模式 40000 指向子 tree）。

运行：python git-demo.py
"""

import hashlib
from pathlib import Path
import zlib
from typing import Iterable, Optional


def _sha1_hex(data: bytes) -> str:
    """对任意字节序列计算 SHA-1，返回 40 位小写十六进制字符串。"""
    return hashlib.sha1(data).hexdigest()


def _object_path(git_dir: Path, oid: str) -> Path:
    """
    由 OID 得到 loose object 的磁盘路径。

    Git 把前 2 位当子目录名，是为了避免单个目录下文件过多、
    文件系统 inode 压力过大；对象 id 本身不包含路径语义。
    """
    # oid 应为 40 位 hex；若传错长度，此处仍按规则拼接，便于暴露问题。
    return git_dir / "objects" / oid[:2] / oid[2:]


def _encode_object(kind: str, body: bytes) -> tuple[str, bytes]:
    """
    将「类型 + 正文」编码为 Git loose object 的字节形式，并返回 OID 与压缩结果。

    参数
    ----
    kind:
        "blob" | "tree" | "commit" 等。Git 在头部用 ASCII 类型名区分对象语义。
    body:
        该类型对象在「解压后」的正文部分（不含头部）。

    返回
    ----
    (oid, zlib_compressed_bytes)
        oid：对「头部+正文」整体做 SHA-1。
        zlib_compressed_bytes：写入 .git/objects/... 文件的内容。

    说明
    ----
    OID 计算的是「未压缩」的完整原始对象字节；压缩只影响磁盘占用与 IO，
    不改变哈希值。因此同一内容永远得到同一 OID（内容寻址）。
    """
    # 头部里的长度必须是 body 的真实字节数（UTF-8 下中文等多字节字符要注意）
    header = f"{kind} {len(body)}\0".encode()
    raw = header + body
    return _sha1_hex(raw), zlib.compress(raw)


def write_object(git_dir: Path, kind: str, body: bytes) -> str:
    """
    把任意 Git 对象写入 .git/objects/（若已存在则跳过写入，OID 仍返回）。

    真实 Git 在对象已存在时也不会重复写盘；依赖「相同 OID 必等价内容」。
    """
    oid, compressed = _encode_object(kind, body)
    obj_path = _object_path(git_dir, oid)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    if not obj_path.exists():
        obj_path.write_bytes(compressed)
    return oid


def read_object(git_dir: Path, oid: str) -> tuple[str, bytes]:
    """
    从磁盘读回一个对象：zlib 解压 → 解析头部 → 返回 (类型, 正文)。

    与 write_object 互为逆过程，对应 roughly `git cat-file -p <oid>`
    里「先知道类型再解析正文」的思路（此处把类型一并返回）。
    """
    data = zlib.decompress(_object_path(git_dir, oid).read_bytes())
    # 第一个 ASCII NUL（0x00）分隔「文本头部」与「正文」
    null = data.index(b"\0")
    header = data[:null].decode()
    kind, size_s = header.split(" ", 1)
    body = data[null + 1 :]
    # 头部声明的长度用于自检；若损坏会在此处失败
    assert len(body) == int(size_s)
    return kind, body


def build_tree_body(entries: Iterable[tuple[int, str, str]]) -> bytes:
    """
    构造 tree 对象的「正文」字节（与 Git 完全一致的二进制格式）。

    参数 entries
    --------------
    每个三元组为 (mode, name, hex_sha1)：
    - mode：Unix 文件模式语义。常见：
        0o100644  普通文件（非可执行）
        0o100755  可执行文件（本 demo 未单独演示）
        0o040000  目录条目，此时 hex_sha1 指向**另一个 tree** 的 OID
    - name：条目名（不含路径分隔符；路径由多层 tree 拼出）
    - hex_sha1：40 位十六进制，内部会转为 20 字节二进制写入

    排序
    ----
    Git 要求 tree 内条目按「name 的字节序列」排序；若顺序不对，
    生成的 tree OID 会与官方 Git 不一致。

    单条目的布局
    ------------
    ASCII: "<mode> <name>\\0"
    后跟 20 字节 raw SHA-1（非 hex 字符串）。
    """
    pieces: list[bytes] = []
    for mode, name, hex_oid in sorted(entries, key=lambda e: e[1]):
        if mode == 0o040000:
            mode_str = "40000"
        else:
            mode_str = f"{mode:o}"
        raw_sha = bytes.fromhex(hex_oid)
        assert len(raw_sha) == 20
        pieces.append(f"{mode_str} {name}\0".encode() + raw_sha)
    return b"".join(pieces)
