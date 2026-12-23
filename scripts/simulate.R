# Independent balanced train/test draws. Class 1 is always the positive class.
simulate_xy <- function(shape, n) {
  y <- rep(0:1, length.out = n)
  x <- switch(shape,
    Clouds = cbind(x1 = rnorm(n, 1.8 * y - 0.9, 0.85), x2 = rnorm(n, 0, 0.85)),
    Moons = {
      a <- runif(n, 0, pi)
      cbind(x1 = y + (1 - 2 * y) * cos(a) + rnorm(n, sd = 0.22),
            x2 = 0.5 * y + (1 - 2 * y) * sin(a) + rnorm(n, sd = 0.22))
    },
    Rings = {
      a <- runif(n, 0, 2 * pi)
      r <- 0.68 + 0.85 * y + rnorm(n, sd = 0.25)
      cbind(x1 = r * cos(a), x2 = r * sin(a))
    }, stop("Unknown shape"))
  list(x = x, y = y)
}

trial <- function(shape, seed) {
  set.seed(seed)
  train <- simulate_xy(shape, 64)
  test <- simulate_xy(shape, 400)
  linear <- glm(y ~ ., data = data.frame(y = train$y, train$x), family = binomial())
  svm <- e1071::svm(x = train$x, y = factor(train$y), kernel = "radial",
                    scale = FALSE, gamma = 1 / (2 * 0.45), cost = 1)
  klr <- KLR(train$y, train$x, kernel = "RBF", sigma2 = 0.45, lambda = 0.005)
  ivm <- IVM(train$y, train$x, kernel = "RBF", sigma2 = 0.45, lambda = 0.005,
             max_vectors = 8, min_gain = 0)
  labels <- cbind(
    Logistic = predict(linear, as.data.frame(test$x), type = "response") >= 0.5,
    SVM = predict(svm, test$x) == "1",
    KLR = drop(predict(klr, test$x)) >= 0.5,
    IVM = drop(predict(ivm, test$x)) >= 0.5
  )
  stopifnot(!anyNA(labels), nrow(labels) == length(test$y), length(ivm$S_ind) == 8)
  errors <- colSums(labels != test$y)
  data.frame(shape, seed, model = names(errors), n_test = nrow(labels),
             errors = unname(errors), error_rate = unname(errors) / nrow(labels))
}
