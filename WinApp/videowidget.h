#pragma once

#include <functional>

#include <QImage>
#include <QWidget>

#include "imgcore/Scanner.h"

class VideoWidget : public QWidget {
	Q_OBJECT

public:
	using QuadEditedCallback = std::function<void(const imgcore::Quad&)>;

	explicit VideoWidget(QWidget* parent = nullptr);

	void setImage(const QImage& image);
	void setQuad(const imgcore::Quad& quad);
	void setQuadEditedCallback(QuadEditedCallback callback);

	const imgcore::Quad& quad() const noexcept { return quad_; }

protected:
	void paintEvent(QPaintEvent* event) override;
	void mousePressEvent(QMouseEvent* event) override;
	void mouseMoveEvent(QMouseEvent* event) override;
	void mouseReleaseEvent(QMouseEvent* event) override;

private:
	QRectF imageRect() const;
	QPointF toWidget(const QPointF& imagePoint) const;
	QPointF toImage(const QPointF& widgetPoint) const;
	int hitTest(const QPointF& widgetPoint) const;

	QImage image_;
	imgcore::Quad quad_;
	bool hasQuad_ = false;
	int dragging_ = -1;
	QuadEditedCallback onQuadEdited_;
};
