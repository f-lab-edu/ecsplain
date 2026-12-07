"""서비스에서 일으키는 에러를 한 곳에 모음.

서비스는 HTTP 를 모르고 '무슨 문제인지'만 알림. 상태 코드로 바꾸는 건 main.py 의 예외 처리기.
"""


class BadRequestError(ValueError):
    """사용자 입력이 잘못돼서 처리할 수 없을 때. API 에서는 400 으로 응답."""


class ArticleValidationError(BadRequestError):
    """기사 본문이 비었거나 너무 짧거나 길 때."""


class PromptNotFoundError(BadRequestError):
    """요청한 프롬프트 버전의 파일이 없을 때.

    (평가·개발 환경에서 config 로 버전을 바꿔 보낸 경우)
    """
