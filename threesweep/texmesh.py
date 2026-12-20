"""Meshes drawn with the photo as a real texture in the 3D view.

pyqtgraph's own mesh item only takes one color per vertex, which blurs
printed text and fine patterns that fall between vertices. Here every
pixel of a face looks up the photo through the part's UV coordinates.
"""

import importlib

import numpy as np
from OpenGL import GL
from OpenGL.GL import shaders
from pyqtgraph.opengl.GLGraphicsItem import GLGraphicsItem
from pyqtgraph.Qt import QT_LIB, QtGui

QtOpenGL = importlib.import_module(f"{QT_LIB}.QtOpenGL")

_VERTEX = """
uniform mat4 u_mvp;
{attr} vec3 a_position;
{attr} vec2 a_texcoord;
{attr} float a_shade;
{out} vec2 v_texcoord;
{out} float v_shade;
void main() {{
    gl_Position = u_mvp * vec4(a_position, 1.0);
    v_texcoord = a_texcoord;
    v_shade = a_shade;
}}
"""

_FRAGMENT = """
#ifdef GL_ES
precision mediump float;
#endif
uniform sampler2D u_texture;
{inp} vec2 v_texcoord;
{inp} float v_shade;
{decl}
void main() {{
    vec4 c = {sample}(u_texture, v_texcoord);
    {target} = vec4(c.rgb * v_shade, 1.0);
}}
"""


class PhotoTexture:
    """The photo, uploaded once and shared by every part's mesh."""

    def __init__(self):
        self.image = None
        self.texture = None
        self._dirty = False

    def set_image(self, rgb):
        self.image = np.ascontiguousarray(np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]))
        self._dirty = True

    def bind(self):
        if self.texture is None:
            self.texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        if self._dirty:
            h, w = self.image.shape[:2]
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, self.image)
            self._dirty = False


def vertex_shades(vertices, faces, light, smooth, weld=None):
    """Simple lighting per corner: smooth parts use vertex normals, boxes keep flat faces."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    if smooth:
        if weld is not None:  # no visible seam where the texture changes to another photo
            faces = weld[faces]
        acc = np.zeros((max(len(vertices), faces.max() + 1), 3))
        for i in range(3):
            np.add.at(acc, faces[:, i], n)
        n = acc[faces]
    else:
        n = np.repeat(n[:, None, :], 3, axis=1)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return 0.55 + 0.45 * np.clip(n @ light, 0.0, 1.0)


class TexturedMesh(GLGraphicsItem):
    _programs = {}

    def __init__(self, texture, light, **mesh):
        super().__init__()
        self.setGLOptions("opaque")
        self.photo = texture
        self.light = light
        self.vbo = QtOpenGL.QOpenGLBuffer(QtOpenGL.QOpenGLBuffer.Type.VertexBuffer)
        self.data = None
        self._upload = False
        self.setMeshData(**mesh)

    def setMeshData(self, vertexes, faces, uv, smooth=True, weld=None):
        """One entry per triangle corner: position, texture coordinate, shade."""
        faces = np.asarray(faces)
        tex = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)
        shade = vertex_shades(np.asarray(vertexes, float), faces, self.light, smooth, weld)
        self.data = np.concatenate(
            [vertexes[faces].reshape(-1, 3), tex[faces].reshape(-1, 2), shade.reshape(-1, 1)], axis=1
        ).astype(np.float32)
        self._upload = True
        self.update()

    @classmethod
    def program(cls):
        ctx = QtGui.QOpenGLContext.currentContext()
        fmt = ctx.format()
        core = fmt.version() >= ((3, 0) if ctx.isOpenGLES() else (3, 1))
        key = id(ctx.shareGroup())
        if key in cls._programs:
            return cls._programs[key]
        if core:
            version = "#version 300 es\n" if ctx.isOpenGLES() else "#version 140\n"
            vs = _VERTEX.format(attr="in", out="out")
            fs = _FRAGMENT.format(inp="in", decl="out vec4 fragColor;", sample="texture", target="fragColor")
        else:
            version = ""
            vs = _VERTEX.format(attr="attribute", out="varying")
            fs = _FRAGMENT.format(inp="varying", decl="", sample="texture2D", target="gl_FragColor")
        prog = shaders.compileProgram(
            shaders.compileShader([version, vs], GL.GL_VERTEX_SHADER),
            shaders.compileShader([version, fs], GL.GL_FRAGMENT_SHADER),
        )
        for loc, name in enumerate(("a_position", "a_texcoord", "a_shade")):
            GL.glBindAttribLocation(prog, loc, name)
        GL.glLinkProgram(prog)
        cls._programs[key] = prog
        ctx.aboutToBeDestroyed.connect(lambda: cls._programs.pop(key, None))
        return prog

    def paint(self):
        if self.data is None or not len(self.data):
            return
        if not self.vbo.isCreated():
            self.vbo.create()
        if self._upload:
            self.vbo.bind()
            self.vbo.allocate(self.data, self.data.nbytes)
            self.vbo.release()
            self._upload = False
        self.setupGLState()
        prog = self.program()
        mvp = np.array(self.mvpMatrix().data(), dtype=np.float32)

        stride = 6 * 4
        self.vbo.bind()
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, stride, None)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, False, stride, GL.GLvoidp(3 * 4))
        GL.glVertexAttribPointer(2, 1, GL.GL_FLOAT, False, stride, GL.GLvoidp(5 * 4))
        self.vbo.release()
        for loc in range(3):
            GL.glEnableVertexAttribArray(loc)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        self.photo.bind()
        with prog:
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(prog, "u_mvp"), 1, False, mvp)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_texture"), 0)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(self.data))
        for loc in range(3):
            GL.glDisableVertexAttribArray(loc)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
